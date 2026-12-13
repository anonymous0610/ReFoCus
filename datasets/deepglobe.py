"""DeepGlobe land cover, cross-domain few-shot protocol of PATNet (CD-FSS): 6 classes, preprocessed
binary masks; episode class = index mod 6, target and reference drawn at random from that class's test
images (reference != target). Default 600 episodes, as in PATNet's loader (--deepglobe-episodes to change).
Layout under --data-root:  Deepglobe/<1..6>/test/origin/*.jpg, Deepglobe/<1..6>/test/groundtruth/*.png
"""
import glob
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class DeepGlobe(Dataset):
    def __init__(self, args):
        self.base = os.path.join(args.data_root, 'Deepglobe')
        self.cats = ['1', '2', '3', '4', '5', '6']
        self.class_ids = list(range(6))
        self.shots = args.shots
        self.n = getattr(args, 'deepglobe_episodes', None) or 600
        self.byclass = {c: sorted(glob.glob(os.path.join(self.base, cat, 'test', 'origin', '*.jpg')))
                        for c, cat in enumerate(self.cats)}
        print('[deepglobe] images per class: ' + ', '.join(f'{self.cats[c]}: {len(v)}' for c, v in self.byclass.items()))

    def __len__(self):
        return self.n

    def _mask(self, jpg, c):
        png = os.path.join(self.base, self.cats[c], 'test', 'groundtruth', os.path.splitext(os.path.basename(jpg))[0] + '.png')
        return torch.tensor((np.array(Image.open(png).convert('L')) >= 128).astype(np.uint8))

    def __getitem__(self, idx):
        c = idx % 6
        pool = self.byclass[c]
        tgt = np.random.choice(pool)
        refs = []
        n_avail = len(pool) - 1
        while len(refs) < self.shots:
            r = np.random.choice(pool)
            if r != tgt and (r not in refs or n_avail <= self.shots):
                refs.append(r)
        return {'ref_imgs': [Image.open(r).convert('RGB') for r in refs],
                'ref_masks': [self._mask(r, c) for r in refs],
                'tgt_img': Image.open(tgt).convert('RGB'), 'tgt_mask': self._mask(tgt, c),
                'class_id': torch.tensor([c])}
