"""SPair-71k used as a one-shot SEGMENTATION benchmark (not keypoint matching).
Each test pair (Layout/large/test.txt) is one episode: the source image with its object mask is the reference,
the target image's object mask is the ground truth. Masks: SPair-71k/Segmentation/<category>/<image>.png
(any non-zero pixel). Pairs whose source or target mask is missing or empty are skipped.
class_id = category (20 PASCAL categories), so the reported mIoU is the mean over categories.
Note: this is NOT comparable with SPair's keypoint (PCK) results.
"""

import json
import os
from os.path import join

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CATEGORIES = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
              'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']


class SPairSeg(Dataset):
    def __init__(self, args, split='test'):
        base = join(args.data_root, 'SPair-71k')
        self.img_path, self.seg_path = join(base, 'JPEGImages'), join(base, 'Segmentation')
        with open(join(base, 'Layout', 'large', f'{split}.txt')) as f:
            pairs = [l.strip() for l in f if l.strip()]
        self.class_ids = list(range(len(CATEGORIES)))
        self.items, skipped = [], 0
        for p in pairs:
            ann = json.load(open(join(base, 'PairAnnotation', split, f'{p}.json')))
            cat = ann['category']
            src, trg = p.split('-')[1], p.split('-')[2].split(':')[0]
            ok = all(os.path.exists(join(self.seg_path, cat, n + '.png')) for n in (src, trg))
            if ok:
                self.items.append((cat, src, trg))
            else:
                skipped += 1
        print(f'[spair_seg] {len(self.items)} pairs ({skipped} skipped: missing masks)')

    def __len__(self):
        return len(self.items)

    def _img(self, cat, n):
        return Image.open(join(self.img_path, cat, n + '.jpg')).convert('RGB')

    def _mask(self, cat, n):
        m = np.array(Image.open(join(self.seg_path, cat, n + '.png'))) > 0
        return torch.tensor(m.astype(np.uint8))

    def __getitem__(self, idx):
        cat, src, trg = self.items[idx]
        return {'ref_imgs': [self._img(cat, src)], 'ref_masks': [self._mask(cat, src)],
                'tgt_img': self._img(cat, trg), 'tgt_mask': self._mask(cat, trg),
                'class_id': torch.tensor([CATEGORIES.index(cat)])}
