"""USIS10K (underwater salient instance segmentation) as one-shot episodes: multi-class TEST split,
one episode per (image, category) pair, target mask = union of that category's instances; the reference
is another test image containing the same category.
Layout under --data-root:  USIS10K/test/*.jpg, USIS10K/multi_class_annotations/multi_class_test_annotations.json
"""
import glob
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class USIS10K(Dataset):
    def __init__(self, args):
        from pycocotools import mask as mask_utils
        self._mu = mask_utils
        root = os.path.join(args.data_root, 'USIS10K')
        self.img_dir = os.path.join(root, 'test')
        data = json.load(open(os.path.join(root, 'multi_class_annotations', 'multi_class_test_annotations.json')))
        self.shots = args.shots
        imgs = {im['id']: im for im in data['images']}
        per = {}
        for a in data['annotations']:
            if a.get('iscrowd', 0) or not a.get('segmentation'):
                continue
            per.setdefault((a['image_id'], a['category_id']), []).append(a)
        self.byclass, self.items = {}, []
        for gid, cat in enumerate(sorted({c for _, c in per})):
            pairs = [(imgs[i], per[(i, c)]) for (i, c) in sorted(per) if c == cat]
            if len(pairs) < 2:
                continue
            self.byclass[gid] = pairs
            self.items += [(gid, j) for j in range(len(pairs))]
        self.class_ids = sorted(self.byclass)
        print(f'[usis10k] {len(self.items)} episodes, {len(self.class_ids)} classes')

    def __len__(self):
        return len(self.items)

    def _mask(self, im, anns):
        h, w = im['height'], im['width']
        m = np.zeros((h, w), dtype=np.uint8)
        for a in anns:
            seg = a['segmentation']
            rle = (self._mu.merge(self._mu.frPyObjects(seg, h, w)) if isinstance(seg, list)
                   else (self._mu.frPyObjects(seg, h, w) if isinstance(seg.get('counts'), list) else seg))
            m |= self._mu.decode(rle).astype(np.uint8)
        return torch.tensor(m)

    def __getitem__(self, idx):
        gid, j = self.items[idx]
        pairs = self.byclass[gid]
        im, anns = pairs[j]
        refs = []
        n_avail = len(pairs) - 1
        while len(refs) < self.shots:
            k = np.random.randint(len(pairs))
            if k != j and (pairs[k] not in refs or n_avail <= self.shots):
                refs.append(pairs[k])
        load = lambda m: Image.open(os.path.join(self.img_dir, m['file_name'])).convert('RGB')
        return {'ref_imgs': [load(ri) for ri, _ in refs],
                'ref_masks': [self._mask(ri, ra) for ri, ra in refs],
                'tgt_img': load(im),
                'tgt_mask': self._mask(im, anns),
                'class_id': torch.tensor([gid])}
