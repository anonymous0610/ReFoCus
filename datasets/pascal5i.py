"""PASCAL-5i few-shot segmentation dataset (--fold 0..3, 5 classes each, 1000 episodes per fold),
following the HSNet protocol; boundary pixels (255) are returned as tgt_ignore_idx and ignored in the metric.
Layout under --data-root:  VOC2012/JPEGImages, VOC2012/SegmentationClassAug, splits/pascal/val/fold{0..3}.txt
"""
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


class Pascal5i(Dataset):
    def __init__(self, args):
        root = args.data_root
        self.img_path = os.path.join(root, 'VOC2012', 'JPEGImages')
        self.ann_path = os.path.join(root, 'VOC2012', 'SegmentationClassAug')
        self.shots, self.image_size = args.shots, args.image_size
        with open(os.path.join(root, 'splits', 'pascal', 'val', f'fold{args.fold}.txt')) as f:
            lines = [l.strip() for l in f.read().splitlines() if l.strip()]
        self.items = [(l.split('__')[0], int(l.split('__')[1]) - 1) for l in lines]
        self.class_ids = [args.fold * 5 + i for i in range(5)]
        self.classwise = {c: [n for n, k in self.items if k == c] for c in range(20)}

    def __len__(self):
        return 1000                                                  # HSNet: 1000 test episodes per fold

    def _raw(self, name):
        return torch.tensor(np.array(Image.open(os.path.join(self.ann_path, name + '.png'))))

    def __getitem__(self, idx):
        name, c = self.items[idx % len(self.items)]
        refs = []
        n_avail = len(self.classwise[c]) - 1
        while len(refs) < self.shots:
            r = np.random.choice(self.classwise[c])
            if r != name and (r not in refs or n_avail <= self.shots):
                refs.append(r)
        raw_t = self._raw(name)
        tgt_mask = (raw_t == c + 1).to(torch.uint8)
        ignore = (raw_t == 255).float()                              # boundary pixels, ignored in the metric
        ignore = F.interpolate(ignore[None, None], size=(self.image_size, self.image_size), mode='nearest')[0, 0]
        return {'ref_imgs': [Image.open(os.path.join(self.img_path, r + '.jpg')).convert('RGB') for r in refs],
                'ref_masks': [(self._raw(r) == c + 1).to(torch.uint8) for r in refs],
                'tgt_img': Image.open(os.path.join(self.img_path, name + '.jpg')).convert('RGB'),
                'tgt_mask': tgt_mask,
                'tgt_ignore_idx': ignore,
                'class_id': torch.tensor([c])}
