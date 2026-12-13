"""ReFoCus: reference-guided content reweighting for in-context segmentation.

Builds on INSID3 (models/insid3.py, unchanged). For every episode (reference image(s) + mask(s), target image):

  1. Object statistics Sigma_fg: the reference object is cut out along its mask (background set to black), cropped
     to its box, and placed n_synth times on black canvases of the input size (longer side in [0.45, 1] x the image
     side, aspect ratio kept, random position, every second copy mirrored, fixed seed). DINOv3 features of the
     copies, per-position mean removed, covariance of the object patches, divided by its trace.
  2. Background statistics Sigma_bg: the reference with object pixels set to black is cut into 16 x 16 blocks; the
     background blocks are tiled at random into n_synth mosaics (fixed seed). Same steps as above.
  3. W_c = (Sigma_fg - Sigma_bg) / max |eigenvalue|;  P = I - B B^T (B: INSID3's positional basis).
  4. Every feature used in cross-image comparisons:  x' = normalise(P x + alpha P W_c P x),  alpha = 1.
  5. Soft backward matching: a target patch is a candidate if the similarity-weighted share of its top-5 reference
     matches lying on the object is >= 0.5 (and it passes INSID3's forward test).
  6. Centred seed ranking: region and reference prototypes minus a shared mean m (debiased features of 200 unlabeled
     COCO train images, computed once and cached).
  7. Multi-seed aggregation: each reference object patch votes for its 5 most similar target patches within 0.2 of
     its best match; candidate regions with >= 60 % of the highest region vote become extra seeds (at most 6 seeds);
     INSID3's merging runs once per seed and the masks are united.
  8. Zoomed second pass when the first mask covers < 25 % of the image (square crop, margin 10 %, at least 5 % of
     the shorter side, cut from the original-resolution target; an empty second mask keeps the first).
Clustering and within-image similarity use the original features, as in INSID3.
"""

import glob as globmod
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import normalize

from models import build_insid3_from_args
from models.insid3 import INSID3
from utils.clustering import compute_cluster_prototypes
from utils.data import downsample_mask, load_image

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class ReFoCus(INSID3):

    # content reweighting
    alpha = 1.0
    n_synth = 2                      # object copies and background mosaics
    seed = 0                         # placements and tiling
    fg_scale_min = 0.45              # copies' longer side in [fg_scale_min, 1] x the image side
    fg_flip = True                   # every second copy mirrored
    bg_block = 16                    # background block size (pixels)
    # centred seed ranking
    center_glob = 'data/COCO2014/train2014/*.jpg'
    center_n = 200
    center_cache = 'output/cache'
    # soft backward matching and multi-seed aggregation
    soft_vote_k = 5
    vote_k, vote_delta = 5, 0.2
    seed_share, max_seeds = 0.6, 6
    # zoomed second pass
    zoom_area, zoom_margin, zoom_min = 0.25, 0.1, 0.05
    _rank = 0

    # ──────── 1. Object statistics ────────

    def _fg_plan(self, H, W):
        """(scale, oy, ox, flip) for each copy, drawn with a fixed seed."""
        gen = torch.Generator(device='cpu').manual_seed(self.seed)
        plan = []
        for i in range(self.n_synth):
            sc = self.fg_scale_min + (1.0 - self.fg_scale_min) * float(torch.rand(1, generator=gen))
            L = max(16, int(round(sc * min(H, W))))
            oy = int(torch.randint(0, H - L + 1, (1,), generator=gen))
            ox = int(torch.randint(0, W - L + 1, (1,), generator=gen))
            plan.append((sc, oy, ox, self.fg_flip and i % 2 == 1))
        return plan

    @torch.no_grad()
    def _object_copies(self, ref_images, ref_masks):
        S_shots, _, H, W = ref_images.shape
        dev = ref_images.device
        black = normalize(torch.zeros(3, 1, 1), mean=MEAN, std=STD).to(dev)
        plan = self._fg_plan(H, W)
        imgs = black.expand(3, H, W).repeat(len(plan), 1, 1, 1).clone()
        masks = torch.zeros(len(plan), H, W, dtype=torch.bool, device=dev)
        for i, (scale, oy, ox, flip) in enumerate(plan):
            s = i % S_shots                                              # copy i from reference i mod k
            m = ref_masks[s].bool()
            if not m.any():
                continue
            ys, xs = torch.where(m)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            crop = torch.where(m[y0:y1, x0:x1], ref_images[s, :, y0:y1, x0:x1], black)
            cm = m[y0:y1, x0:x1].float()
            if flip:
                crop, cm = crop.flip(-1), cm.flip(-1)
            L = max(16, int(round(scale * min(H, W))))
            bh, bw = y1 - y0, x1 - x0                                    # aspect ratio kept, longer side = L
            f_ = L / max(bh, bw)
            Lh, Lw = max(1, int(round(bh * f_))), max(1, int(round(bw * f_)))
            dy, dx = (L - Lh) // 2, (L - Lw) // 2
            up = F.interpolate(crop.unsqueeze(0), size=(Lh, Lw), mode='bilinear', align_corners=False)[0]
            um = F.interpolate(cm[None, None], size=(Lh, Lw), mode='nearest')[0, 0] > 0.5
            imgs[i, :, oy + dy:oy + dy + Lh, ox + dx:ox + dx + Lw] = up
            masks[i, oy + dy:oy + dy + Lh, ox + dx:ox + dx + Lw] = um
        return imgs, masks

    @torch.no_grad()
    def _sigma_fg(self, ref_images, ref_masks):
        imgs, masks = self._object_copies(ref_images, ref_masks)
        feats = []
        for i in range(0, imgs.shape[0], 4):
            fm = F.normalize(self._extract_features(imgs[i:i + 4].unsqueeze(0)), p=2, dim=2)
            feats.append(fm[0].flatten(2).double())                      # (b, C, h*w)
        X = torch.cat(feats)                                             # (n, C, h*w)
        h = w = int(round(X.shape[2] ** 0.5))
        obj = torch.stack([downsample_mask(mk[None, None], h, w).flatten() if mk.any()
                           else torch.zeros(h * w, dtype=torch.bool, device=mk.device) for mk in masks])
        X = X - X.mean(dim=0, keepdim=True)                              # remove position
        X = X.permute(1, 0, 2)[:, obj]                                   # object patches only
        if X.shape[1] == 0:
            return torch.zeros(X.shape[0], X.shape[0], dtype=torch.float64, device=X.device)
        S = X @ X.T / X.shape[1]
        return S / torch.trace(S)

    # ──────── 2. Background statistics ────────

    @torch.no_grad()
    def _sigma_bg(self, ref_images, ref_masks):
        S_shots, _, H, W = ref_images.shape
        Bk = int(self.bg_block)
        h, w = H // Bk, W // Bk
        black = normalize(torch.zeros(3, 1, 1), mean=MEAN, std=STD).to(ref_images.device)
        blocks = []
        for s in range(S_shots):
            m = downsample_mask(ref_masks[s:s+1].unsqueeze(1), h, w).flatten()
            img = torch.where(ref_masks[s].bool(), black, ref_images[s])  # object pixels -> black
            b = img[:, :h * Bk, :w * Bk].reshape(3, h, Bk, w, Bk).permute(1, 3, 0, 2, 4).reshape(h * w, 3, Bk, Bk)
            blocks.append(b[~m])                                         # background blocks only, pooled over shots
        blocks = torch.cat(blocks)
        if blocks.shape[0] == 0:                                         # object covers the whole image
            C = self.positional_basis.shape[0]
            return torch.zeros(C, C, dtype=torch.float64, device=ref_images.device)
        gen = torch.Generator(device=ref_images.device).manual_seed(self.seed + 1)
        n = self.n_synth
        idx = torch.randint(0, blocks.shape[0], (n, h * w), device=ref_images.device, generator=gen)
        synth = blocks[idx].reshape(n, h, w, 3, Bk, Bk).permute(0, 3, 1, 4, 2, 5).reshape(n, 3, h * Bk, w * Bk)
        if synth.shape[-2:] != (H, W):
            synth = F.interpolate(synth, size=(H, W), mode='nearest')
        feats = []
        for i in range(0, n, 4):
            fm = F.normalize(self._extract_features(synth[i:i + 4].unsqueeze(0)), p=2, dim=2)
            feats.append(fm[0].flatten(2).double())
        X = torch.cat(feats)
        X = X - X.mean(dim=0, keepdim=True)                              # remove position
        X = X.permute(1, 0, 2).reshape(X.shape[1], -1)
        S = X @ X.T / X.shape[1]
        return S / torch.trace(S)

    # ──────── 3-4. Position-free content reweighting ────────

    @torch.no_grad()
    def _content_matrix(self, ref_images, ref_masks):
        Mc = self._sigma_fg(ref_images, ref_masks) - self._sigma_bg(ref_images, ref_masks)
        return Mc / torch.linalg.eigvalsh(Mc).abs().max().clamp(min=1e-12)

    def _debias_features(self, fmaps_norm):
        Wm = getattr(self, '_fg_W', None)
        if Wm is None:
            return INSID3._debias_features(self, fmaps_norm)
        B_, T, C, H, W_ = fmaps_norm.shape
        X = fmaps_norm.reshape(B_ * T, C, H * W_)
        Pb = self.positional_basis.to(device=X.device, dtype=X.dtype)
        Wm = Wm.to(device=X.device, dtype=X.dtype)
        X2 = X - torch.matmul(Pb, torch.matmul(Pb.T, X)) + self.alpha * torch.matmul(Wm, X)
        return F.normalize(X2.reshape(B_, T, C, H, W_), p=2, dim=2)

    # ──────── 5. Soft backward matching (+ reverse votes for multi-seed) ────────

    def _locate_candidates(self, sim_maps, ref_masks, feat_tgt_deb, ref_prototype, h, w):
        sim_fwd = torch.einsum('bchw,cd->bhw', feat_tgt_deb, ref_prototype).squeeze(0)   # INSID3's forward test
        forward_mask = sim_fwd > 0
        if forward_mask.sum() == 0:
            forward_mask = sim_fwd > float(torch.quantile(sim_fwd.float(), 0.9))
        score = torch.zeros(h * w, dtype=torch.float32, device=feat_tgt_deb.device)
        for m, sm in enumerate(sim_maps):
            sim0 = sm[0]                                                 # (Hs, Ws, h, w)
            Hs, Ws = sim0.shape[:2]
            ref_flat = downsample_mask(ref_masks[m:m+1], Hs, Ws).reshape(-1).float()
            S2 = sim0.reshape(Hs * Ws, h * w).float()                    # (reference patches, target patches)
            k = min(self.soft_vote_k, S2.shape[0])
            vals, idx = torch.topk(S2, k, dim=0)                         # top-k reference matches per target patch
            wts = vals.clamp(min=0) + 1e-6
            score += (wts * ref_flat[idx]).sum(dim=0) / wts.sum(dim=0)
        backward_mask = (score / len(sim_maps)).reshape(h, w) >= 0.5
        self._votes = self._reverse_votes(sim_maps, ref_masks, h, w)
        return forward_mask & backward_mask

    def _reverse_votes(self, sim_maps, ref_masks, h, w):
        votes = torch.zeros(h * w, device=sim_maps[0].device, dtype=torch.float32)
        for m, sim_m in enumerate(sim_maps):
            sim0 = sim_m[0]
            Hs, Ws = sim0.shape[:2]
            obj = downsample_mask(ref_masks[m:m+1], Hs, Ws).reshape(-1)
            S_obj = sim0.reshape(Hs * Ws, h * w)[obj].float()            # (object patches, target patches)
            if S_obj.shape[0] == 0:
                continue
            k = min(self.vote_k, S_obj.shape[1])
            vals, idx = torch.topk(S_obj, k, dim=1)
            keep = vals >= (vals[:, :1] - self.vote_delta)
            votes.index_add_(0, idx[keep], torch.ones(int(keep.sum()), device=votes.device))
        return votes.reshape(h, w)

    # ──────── 6-7. Centred seed ranking and multi-seed aggregation ────────

    @torch.no_grad()
    def _center_mean(self):
        if getattr(self, '_center_m', None) is not None:
            return self._center_m
        cache = os.path.join(self.center_cache, f'center_mean_{self.image_size}_{self.center_n}.pt')
        if os.path.exists(cache):
            m = torch.load(cache, map_location='cpu')
        else:
            paths = sorted(globmod.glob(self.center_glob))
            if not paths:
                raise SystemExit(f'No images found for the shared mean: {self.center_glob!r} (see README)')
            rng = np.random.default_rng(0)
            paths = [paths[i] for i in rng.choice(len(paths), size=min(self.center_n, len(paths)), replace=False)]
            acc, cnt = None, 0
            for p in paths:
                x, _ = load_image(Image.open(p).convert('RGB'), self._transform, self.device)
                fm = F.normalize(self._extract_features(x.unsqueeze(0)), p=2, dim=2)
                deb = INSID3._debias_features(self, fm)[0, 0].float()
                v = deb.reshape(deb.shape[0], -1).double().sum(dim=1)
                acc = v if acc is None else acc + v
                cnt += deb.shape[1] * deb.shape[2]
            m = (acc / cnt).float().cpu()
            if self._rank == 0:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                torch.save(m, cache)
        self._center_m = m.to(self.device)
        return self._center_m

    def _seed_and_aggregate(self, candidate_mask, cluster_labels, cluster_protos, K,
                            ref_prototype, feat_tgt, feat_tgt_deb, h, w):
        matched_mask = candidate_mask & (cluster_labels >= 0)
        if matched_mask.sum() == 0:
            return candidate_mask
        matched_ids, n_pixels = cluster_labels[matched_mask].unique(return_counts=True)
        all_areas = cluster_labels[cluster_labels >= 0].unique(return_counts=True)[1]
        per_cluster = torch.zeros(K, device=cluster_labels.device)
        per_cluster[matched_ids] = n_pixels.float()
        area_weights = per_cluster / all_areas

        m = self._center_mean().to(cluster_protos.dtype)                 # centred seed ranking
        cp = F.normalize(cluster_protos[matched_ids] - m, p=2, dim=1)
        rp = F.normalize(ref_prototype[:, 0] - m.to(ref_prototype.dtype), p=2, dim=0)
        seed_id = matched_ids[int(torch.argmax((cp @ rp.to(cp.dtype)).float()).item())].item()

        seeds = [seed_id]                                                # multi-seed aggregation
        votes = getattr(self, '_votes', None)
        if votes is not None:
            lab = cluster_labels.reshape(-1)
            cluster_votes = torch.zeros(K, device=lab.device).index_add_(0, lab, votes.reshape(-1).float())
            cv = cluster_votes[matched_ids]
            if cv.max() > 0:
                for i_ in torch.argsort(cv, descending=True).tolist():
                    if len(seeds) >= self.max_seeds or cv[i_] < self.seed_share * cv.max():
                        break
                    cid = matched_ids[i_].item()
                    if cid not in seeds:
                        seeds.append(cid)
        self._n_seeds = len(seeds)

        feat_tgt_flat = feat_tgt[0].reshape(feat_tgt.shape[1], -1).permute(1, 0)
        orig_protos = compute_cluster_prototypes(feat_tgt_flat, cluster_labels.view(-1), K)
        fg_sim = torch.einsum('bchw,cd->bhw', feat_tgt_deb, ref_prototype).squeeze(0)
        cross_sim = torch.empty(K, device=fg_sim.device, dtype=fg_sim.dtype)
        for k in range(K):
            idx = (cluster_labels == k)
            cross_sim[k] = fg_sim[idx].mean() if idx.any() else 0.0
        final_mask = torch.zeros(h, w, dtype=torch.bool, device=cluster_labels.device)
        valid = cluster_labels >= 0
        for sid in seeds:                                                # one seed = INSID3's own merging
            intra_sim = torch.einsum('c,kc->k', orig_protos[sid], orig_protos)
            aw = area_weights.clone()
            aw[sid] = 1.0
            combined = cross_sim * intra_sim * aw.to(cross_sim.dtype)
            final_mask[valid] |= combined[cluster_labels[valid]] > self.merge_threshold
        return final_mask

    # ──────── 8. Zoomed second pass ────────

    def set_target(self, img):
        self._tgt_pil = img
        return INSID3.set_target(self, img)

    @staticmethod
    def _square_box(y0, y1, x0, x1, Himg, Wimg, margin, min_frac):
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        side = max(y1 - y0, x1 - x0) * (1 + 2 * margin)
        side = max(side, min_frac * min(Himg, Wimg))
        sh, sw = min(side, Himg), min(side, Wimg)
        top = min(max(cy - sh / 2, 0), Himg - sh)
        left = min(max(cx - sw / 2, 0), Wimg - sw)
        return int(round(top)), int(round(top + sh)), int(round(left)), int(round(left + sw))

    @torch.no_grad()
    def _zoom_pass(self, ref_images, ref_masks, M1):
        pil = getattr(self, '_tgt_pil', None)
        if pil is None or not M1.any() or float(M1.float().mean()) >= self.zoom_area:
            return M1, 0.0
        H1, W1 = M1.shape
        ow, oh = pil.size
        ys, xs = torch.where(M1)
        y0, y1 = int(ys.min()) / H1 * oh, (int(ys.max()) + 1) / H1 * oh
        x0, x1 = int(xs.min()) / W1 * ow, (int(xs.max()) + 1) / W1 * ow
        t, b, l, r = self._square_box(y0, y1, x0, x1, oh, ow, self.zoom_margin, self.zoom_min)
        if b - t < 2 or r - l < 2:
            return M1, 0.0
        crop, _ = load_image(pil.crop((l, t, r, b)), self._transform, self.device)
        if crop.dim() == 3:
            crop = crop.unsqueeze(0)
        M2 = INSID3.predict_mask(self, ref_images, ref_masks, crop)
        if not M2.any():                                                 # never erase a detection
            return M1, 0.0
        by0, by1 = int(round(t / oh * H1)), int(round(b / oh * H1))
        bx0, bx1 = int(round(l / ow * W1)), int(round(r / ow * W1))
        by1, bx1 = max(by1, by0 + 1), max(bx1, bx0 + 1)
        M2r = F.interpolate(M2.float()[None, None], size=(by1 - by0, bx1 - bx0),
                            mode='bilinear', align_corners=False)[0, 0] > 0.5
        out = M1.clone()
        out[by0:by1, bx0:bx1] = M2r.to(out.dtype)
        return out, 1.0

    # ──────── Episode ────────

    @torch.no_grad()
    def predict_mask(self, ref_images, ref_masks, tgt_image):
        Wc = self._content_matrix(ref_images, ref_masks)
        Pb = self.positional_basis.double()
        P = torch.eye(Pb.shape[0], dtype=Pb.dtype, device=Pb.device) - Pb @ Pb.T
        self._fg_W = P @ Wc @ P                                          # outside the positional subspace
        M1 = INSID3.predict_mask(self, ref_images, ref_masks, tgt_image)
        M1, zoomed = self._zoom_pass(ref_images, ref_masks, M1)
        self._last_measures = {'zoomed': zoomed, 'n_seeds': float(getattr(self, '_n_seeds', 1))}
        return M1


def build_refocus_from_args(args):
    """Build INSID3 with its usual settings, then switch to ReFoCus."""
    model = build_insid3_from_args(args)
    model.__class__ = ReFoCus
    model._rank = getattr(args, 'rank', 0)
    return model
