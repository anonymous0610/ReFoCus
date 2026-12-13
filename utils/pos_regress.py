"""Per-image positional-pattern removal for INSID3 (training-free).

After INSID3's own debiasing, each image's patch features X (C x N, N = h*w) are regressed, separately for
every image, on a fixed set of smooth 2D cosine functions of (row, column), and the fitted part is subtracted:
    X  <-  normalise( X - gamma * (X Phi) Phi^T ),    Phi: orthonormal cosine basis (N x m)
The constant function is never included (that would be per-image centring).
  low      : cosine orders (u, v) with max(u, v) in 1..3   (15 functions), gamma = 1
  low_half : the same, gamma = 0.5
  mid      : cosine orders with max(u, v) in 4..7          (48 functions), gamma = 1
Applied wherever INSID3 uses its debiased features (all reference-target comparisons); clustering and the
within-image similarity keep the original features.

Place this file in utils/.
"""

import math
import types

import torch
import torch.nn.functional as F

from models.insid3 import INSID3

MODES = {'low': (1, 3, 1.0), 'low_half': (1, 3, 0.5), 'mid': (4, 7, 1.0)}


def cosine_basis(h, w, lo, hi, device, dtype=torch.float32):
    """Orthonormal 2D cosine functions with lo <= max(u, v) <= hi, as columns (h*w x m)."""
    i = (torch.arange(h, device=device, dtype=torch.float64) + 0.5) / h
    j = (torch.arange(w, device=device, dtype=torch.float64) + 0.5) / w
    cols = []
    for u in range(hi + 1):
        for v in range(hi + 1):
            if lo <= max(u, v) <= hi:
                cols.append((torch.cos(math.pi * u * i)[:, None] * torch.cos(math.pi * v * j)[None, :]).flatten())
    Q, _ = torch.linalg.qr(torch.stack(cols, dim=1))
    return Q.to(dtype)


def _debias_with_pos_regress(self, fmaps_norm):
    deb = INSID3._debias_features(self, fmaps_norm)                       # INSID3's own debiasing first
    B_, T, C, H, W = deb.shape
    key = (H, W, self._pos_mode)
    if getattr(self, '_pos_phi_key', None) != key:
        lo, hi, _ = MODES[self._pos_mode]
        self._pos_phi = cosine_basis(H, W, lo, hi, deb.device)
        self._pos_phi_key = key
    gamma = MODES[self._pos_mode][2]
    X = deb.reshape(B_ * T, C, H * W).float()
    Phi = self._pos_phi
    X = X - gamma * torch.matmul(torch.matmul(X, Phi), Phi.T)            # per image: remove the smooth fit
    return F.normalize(X.reshape(B_, T, C, H, W), p=2, dim=2).to(deb.dtype)


def install_pos_regress(model, mode):
    """Switch this model instance to INSID3 debiasing + per-image positional-pattern removal."""
    if mode not in MODES:
        raise SystemExit(f'--pos-regress must be off or one of {list(MODES)}')
    model._pos_mode = mode
    model._debias_features = types.MethodType(_debias_with_pos_regress, model)
