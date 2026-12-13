"""CelebAMask-HQ face-part segmentation as one-shot episodes (our protocol, fixed in advance):
images 28000-29999 (the last annotation folder) are the evaluation pool; 10 part classes, left/right and
upper/lower parts merged: skin, hair, nose, eyes, brows, ears, lips, mouth, neck, cloth.
1000 episodes, class = episode index mod 10; target and reference drawn at random among images that contain
the part (reference != target). Masks are 512 x 512, images 1024 x 1024 (INSID3 resizes both).
Layout under --data-root:  CelebAMask-HQ/CelebA-HQ-img/<id>.jpg, CelebAMask-HQ/CelebAMask-HQ-mask-anno/<k>/<id:05d>_<part>.png
"""
import glob
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

PARTS = {'skin': ['skin'], 'hair': ['hair'], 'nose': ['nose'], 'eyes': ['l_eye', 'r_eye'],
         'brows': ['l_brow', 'r_brow'], 'ears': ['l_ear', 'r_ear'], 'lips': ['u_lip', 'l_lip'],
         'mouth': ['mouth'], 'neck': ['neck'], 'cloth': ['cloth']}


class CelebAMaskHQ(Dataset):
    def __init__(self, args, ids=range(28000, 30000), n_episodes=1000):
        root = os.path.join(args.data_root, 'CelebAMask-HQ')
        self.img_dir = os.path.join(root, 'CelebA-HQ-img')
        self.ann_dir = os.path.join(root, 'CelebAMask-HQ-mask-anno')
        self.shots, self.n = args.shots, n_episodes
        self.names = list(PARTS)
        self.class_ids = list(range(len(self.names)))
        self.has = {c: [] for c in self.class_ids}
        for i in ids:
            folder = os.path.join(self.ann_dir, str(i // 2000))
            for c, name in enumerate(self.names):
                if any(os.path.exists(os.path.join(folder, f'{i:05d}_{p}.png')) for p in PARTS[name]):
                    self.has[c].append(i)
        print('[celebamask] images per part: ' + ', '.join(f'{self.names[c]} {len(v)}' for c, v in self.has.items()))

    def __len__(self):
        return self.n

    def _mask(self, i, c):
        folder = os.path.join(self.ann_dir, str(i // 2000))
        m = None
        for p in PARTS[self.names[c]]:
            f = os.path.join(folder, f'{i:05d}_{p}.png')
            if os.path.exists(f):
                a = np.array(Image.open(f).convert('L')) > 0
                m = a if m is None else (m | a)
        return torch.tensor(m.astype(np.uint8))

    def __getitem__(self, idx):
        c = idx % len(self.class_ids)
        pool = self.has[c]
        tgt = int(np.random.choice(pool))
        refs = []
        n_avail = len(pool) - 1
        while len(refs) < self.shots:
            r = int(np.random.choice(pool))
            if r != tgt and (r not in refs or n_avail <= self.shots):
                refs.append(r)
        img = lambda i: Image.open(os.path.join(self.img_dir, f'{i}.jpg')).convert('RGB')
        return {'ref_imgs': [img(r) for r in refs], 'ref_masks': [self._mask(r, c) for r in refs],
                'tgt_img': img(tgt), 'tgt_mask': self._mask(tgt, c), 'class_id': torch.tensor([c])}
