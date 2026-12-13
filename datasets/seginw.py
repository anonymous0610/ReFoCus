"""SegInW (Segmentation in the Wild) as one-shot episodes: 'valid' splits of selected natural-object
subsets; one episode per (image, category) pair, target mask = union of that category's instances.
Layout under --data-root:  seginw/<Subset>/valid/*.jpg + _annotations_min1cat.coco.json
"""
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

# SegInW subsets that fit "natural objects, class-level, structurally distinct from the background",
# chosen in advance. Excluded: parts (Airplane-Parts, House-Parts), medical (Brain-Tumor), thin structures
# (Poles, Rail), stuff-like (Salmon-Fillet) and hands (Hand, Hand-Metal).
SEGINW_DEFAULT = ['Bottles', 'Chicken', 'Cows', 'Electric-Shaver', 'Elephants', 'Fruits', 'Garbage',
                  'Ginger-Garlic', 'HouseHold-Items', 'Nutterfly-Squireel', 'Phones', 'Puppies',
                  'Strawberry', 'Tablets', 'Toolkits', 'Trash', 'Watermelon']


class SegInW(Dataset):
    def __init__(self, args):
        from pycocotools import mask as mask_utils
        self._mu = mask_utils
        root = os.path.join(args.data_root, 'seginw')
        subsets = getattr(args, 'seginw_subsets', None) or SEGINW_DEFAULT
        self.shots = args.shots
        self.items, self.byclass, self.anns, self.imgs = [], {}, {}, {}
        gid = 0
        for sub in subsets:
            d = os.path.join(root, sub, 'valid')
            jf = glob.glob(os.path.join(d, '*.coco.json'))
            if not jf:
                print(f'[seginw] skipping {sub}: no valid/*.coco.json')
                continue
            data = json.load(open(jf[0]))
            imgs = {im['id']: im for im in data['images']}
            per = {}
            for a in data['annotations']:
                if a.get('iscrowd', 0) or not a.get('segmentation'):
                    continue
                per.setdefault((a['image_id'], a['category_id']), []).append(a)
            cats = sorted({k[1] for k in per})
            for cat in cats:
                pairs = [(d, imgs[i], per[(i, cat)]) for (i, c) in sorted(per) if c == cat]
                if len(pairs) < 2:                                   # need a different reference image
                    continue
                self.byclass[gid] = pairs
                self.items += [(gid, j) for j in range(len(pairs))]
                gid += 1
        self.class_ids = sorted(self.byclass)
        print(f'[seginw] {len(self.items)} episodes, {len(self.class_ids)} classes')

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
        d, im, anns = pairs[j]
        refs = []
        n_avail = len(pairs) - 1
        while len(refs) < self.shots:
            k = np.random.randint(len(pairs))
            if k != j and (pairs[k] not in refs or n_avail <= self.shots):
                refs.append(pairs[k])
        return {'ref_imgs': [Image.open(os.path.join(rd, ri['file_name'])).convert('RGB') for rd, ri, _ in refs],
                'ref_masks': [self._mask(ri, ra) for _, ri, ra in refs],
                'tgt_img': Image.open(os.path.join(d, im['file_name'])).convert('RGB'),
                'tgt_mask': self._mask(im, anns),
                'class_id': torch.tensor([gid])}
