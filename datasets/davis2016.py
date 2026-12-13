"""DAVIS 2016 (validation, 20 sequences, 480p) as one-shot episodes, the standard semi-supervised protocol:
the reference is frame 0 of each sequence with its mask, every later frame is a target (1,356 episodes).
class_id = sequence index, so the reported mIoU is the mean over sequences of each sequence's IoU;
the per-frame region similarity J (DAVIS's main region measure) comes from episodes.csv with davis_j.py.
Layout under --data-root:  DAVIS2016/JPEGImages/480p/<seq>/*.jpg, DAVIS2016/Annotations/480p/<seq>/*.png
"""
import glob
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

VAL_2016 = ['blackswan', 'bmx-trees', 'breakdance', 'camel', 'car-roundabout', 'car-shadow', 'cows',
            'dance-twirl', 'dog', 'drift-chicane', 'drift-straight', 'goat', 'horsejump-high', 'kite-surf',
            'libby', 'motocross-jump', 'paragliding-launch', 'parkour', 'scooter-black', 'soapbox']


class DAVIS2016(Dataset):
    def __init__(self, args):
        root = os.path.join(args.data_root, 'DAVIS2016')
        self.img_dir = os.path.join(root, 'JPEGImages', '480p')
        self.ann_dir = os.path.join(root, 'Annotations', '480p')
        self.shots = 1                                               # the protocol has one reference: frame 0
        self.seqs = [s for s in VAL_2016 if os.path.isdir(os.path.join(self.img_dir, s))]
        self.items = []
        for si, s in enumerate(self.seqs):
            frames = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(self.img_dir, s)) if f.endswith('.jpg'))
            self.items += [(si, frames[0], f) for f in frames[1:]]
        self.class_ids = list(range(len(self.seqs)))
        print(f'[davis2016] {len(self.seqs)} sequences, {len(self.items)} episodes')

    def __len__(self):
        return len(self.items)

    def _img(self, s, f):
        return Image.open(os.path.join(self.img_dir, s, f + '.jpg')).convert('RGB')

    def _mask(self, s, f):
        return torch.tensor((np.array(Image.open(os.path.join(self.ann_dir, s, f + '.png')).convert('L')) > 0).astype(np.uint8))

    def __getitem__(self, idx):
        si, f0, f = self.items[idx]
        s = self.seqs[si]
        return {'ref_imgs': [self._img(s, f0)], 'ref_masks': [self._mask(s, f0)],
                'tgt_img': self._img(s, f), 'tgt_mask': self._mask(s, f),
                'class_id': torch.tensor([si])}
