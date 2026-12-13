"""Tolerant backward matching for plain INSID3 (training-free).

For each target patch and each reference:
    O = highest similarity to any reference patch INSIDE the mask   (object)
    G = highest similarity to any reference patch OUTSIDE the mask  (background)
INSID3's rule is O > G (the single best match is an object patch). The tolerant rule is
    backward candidate  if  O >= G - delta
so a target patch whose best object match is only slightly below its best background match (a near-tie,
e.g. 0.62 vs 0.63) is kept, while patches clearly closer to the background are still rejected.
Several shots: per-reference votes, then INSID3's majority rule (at least half of the references).
The forward test (similarity to the prototype > 0, top-10% fallback) is INSID3's own.
delta = 0 is not installed at all, so INSID3 runs unchanged.
Adaptive version (--bw-min-cand c > 0): the tolerant rule is used ONLY when INSID3's strict rule finds fewer
than a share c of the target patches as candidates (e.g. c = 0.02); otherwise INSID3's own candidates are kept.

Diagnostics per episode (model._last_bw): share of target patches that are candidates, and share added
by the tolerance compared with delta = 0.

Place this file in utils/.
"""

import math
import types

import torch

from utils.data import downsample_mask


def _locate_candidates_margin(self, sim_maps, ref_masks, feat_tgt_deb, ref_prototype, h, w):
    sim_fwd = torch.einsum('bchw,cd->bhw', feat_tgt_deb, ref_prototype).squeeze(0)
    forward_mask = sim_fwd > 0
    if forward_mask.sum() == 0:
        forward_mask = sim_fwd > float(torch.quantile(sim_fwd.float(), 0.9))
    votes_tol = torch.zeros(h * w, device=feat_tgt_deb.device)
    votes_nn = torch.zeros(h * w, device=feat_tgt_deb.device)
    for m, sm in enumerate(sim_maps):
        sim0 = sm[0]                                                     # (hr, wr, h, w)
        Hs, Ws = sim0.shape[:2]
        obj = downsample_mask(ref_masks[m:m+1], Hs, Ws).reshape(-1).bool()
        S2 = sim0.reshape(Hs * Ws, h * w).float()                        # (reference patches, target patches)
        O = S2[obj].max(dim=0).values
        G = S2[~obj].max(dim=0).values if (~obj).any() else torch.full_like(O, -float('inf'))
        votes_tol += (O >= G - self._bw_delta).float()
        votes_nn += (O > G).float()
    need = math.ceil(len(sim_maps) / 2)
    cand_tol = forward_mask & (votes_tol >= need).reshape(h, w)
    cand_nn = forward_mask & (votes_nn >= need).reshape(h, w)
    n = float(h * w)
    strict_frac = float(cand_nn.sum()) / n
    use_tol = self._bw_min_cand <= 0 or strict_frac < self._bw_min_cand          # adaptive switch
    cand = cand_tol if use_tol else cand_nn
    self._last_bw = {'cand_frac': float(cand.sum()) / n, 'strict_frac': strict_frac,
                     'rescued_frac': float((cand & ~cand_nn).sum()) / n, 'tol_used': float(use_tol)}
    return cand


def install_bw_margin(model, delta, min_cand=0.0):
    """Use the tolerant backward rule on this model instance (delta > 0); with min_cand > 0 only when
    INSID3's strict rule finds fewer than that share of candidates."""
    model._bw_delta = float(delta)
    model._bw_min_cand = float(min_cand)
    model._locate_candidates = types.MethodType(_locate_candidates_margin, model)
    return model
