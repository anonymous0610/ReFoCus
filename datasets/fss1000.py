"""FSS-1000 one-shot segmentation dataset (test split: 240 classes x 10 images = 2400 episodes),
following the HSNet protocol: the reference is another image (1..10) of the same class.
Layout under --data-root:  FSS-1000/<class>/<n>.jpg|png  and  splits/fss/test.txt
"""
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


class FSS1000(Dataset):
    def __init__(self, args):
        root = args.data_root
        with open(os.path.join(root, 'splits', 'fss', 'test.txt')) as f:
            cats = [c.strip() for c in f.read().splitlines() if c.strip()]
        self.categories = sorted(cats)
        self.base = os.path.join(root, 'FSS-1000')
        self.shots = args.shots
        self.class_ids = list(range(len(self.categories)))
        self.items = []
        for ci, cat in enumerate(self.categories):
            for p in sorted(glob.glob(os.path.join(self.base, cat, '*.jpg'))):
                self.items.append((p, ci))

    def __len__(self):
        return len(self.items)

    @staticmethod
    def _mask(jpg):
        m = np.array(Image.open(os.path.splitext(jpg)[0] + '.png').convert('L'))
        return torch.tensor((m >= 128).astype(np.uint8))

    def __getitem__(self, idx):
        tgt, ci = self.items[idx]
        folder = os.path.dirname(tgt)
        refs = []
        n_avail = 9
        while len(refs) < self.shots:                               # HSNet: support among 1..10, != query
            r = os.path.join(folder, f'{np.random.choice(range(1, 11))}.jpg')
            if r != tgt and (r not in refs or n_avail <= self.shots):
                refs.append(r)
        return {'ref_imgs': [Image.open(r).convert('RGB') for r in refs],
                'ref_masks': [self._mask(r) for r in refs],
                'tgt_img': Image.open(tgt).convert('RGB'),
                'tgt_mask': self._mask(tgt),
                'class_id': torch.tensor([ci])}
