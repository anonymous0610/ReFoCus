"""DAVIS 2017 (validation, 30 sequences, 480p) as one-shot episodes, the standard semi-supervised protocol:
every object annotated in a sequence's first frame is tracked separately - the reference is frame 0 with
that object's mask, every later frame is a target (target mask = that object's pixels, possibly empty).
class_id = object index (sequence x object), so the reported mIoU is the mean over objects of each object's
IoU; the usual per-frame region similarity J comes from episodes.csv with davis_j.py (J per object, averaged).
Layout under --data-root:  DAVIS2017/JPEGImages/480p/<seq>/*.jpg, DAVIS2017/Annotations/480p/<seq>/*.png
(palette PNGs, one value per object), DAVIS2017/ImageSets/2017/val.txt
"""

import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class DAVIS2017(Dataset):
    def __init__(self, args):
        root = os.path.join(args.data_root, 'DAVIS2017')
        self.img_dir = os.path.join(root, 'JPEGImages', '480p')
        self.ann_dir = os.path.join(root, 'Annotations', '480p')
        with open(os.path.join(root, 'ImageSets', '2017', 'val.txt')) as f:
            seqs = [l.strip() for l in f if l.strip()]
        self.objects, self.items = [], []                                # objects: (seq, object value)
        for s in seqs:
            frames = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(self.img_dir, s)) if f.endswith('.jpg'))
            first = np.array(Image.open(os.path.join(self.ann_dir, s, frames[0] + '.png')))
            for v in sorted(int(x) for x in np.unique(first) if 0 < x < 255):
                oi = len(self.objects)
                self.objects.append((s, v))
                self.items += [(oi, frames[0], f) for f in frames[1:]]
        self.class_ids = list(range(len(self.objects)))
        print(f'[davis2017] {len(seqs)} sequences, {len(self.objects)} objects, {len(self.items)} episodes')

    def __len__(self):
        return len(self.items)

    def _img(self, s, f):
        return Image.open(os.path.join(self.img_dir, s, f + '.jpg')).convert('RGB')

    def _mask(self, s, f, v):
        return torch.tensor((np.array(Image.open(os.path.join(self.ann_dir, s, f + '.png'))) == v).astype(np.uint8))

    def __getitem__(self, idx):
        oi, f0, f = self.items[idx]
        s, v = self.objects[oi]
        return {'ref_imgs': [self._img(s, f0)], 'ref_masks': [self._mask(s, f0, v)],
                'tgt_img': self._img(s, f), 'tgt_mask': self._mask(s, f, v),
                'class_id': torch.tensor([oi])}
