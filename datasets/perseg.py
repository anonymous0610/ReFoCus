"""PerSeg (personalized segmentation, PerSAM) in INSID3's episode format, following PerSAM's protocol:
for every object, image '00' with its mask is the reference and every other image of that object is a
target. class_id = object index, so the reported mIoU is the mean over objects of each object's IoU
(intersections and unions summed over its targets), exactly as PerSAM's eval_miou.py.
Layout under --data-root:  PerSeg/Images/<object>/*.jpg, PerSeg/Annotations/<object>/*.png
"""

import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class PerSeg(Dataset):
    def __init__(self, args, ref_idx='00'):
        root = os.path.join(args.data_root, 'PerSeg')
        self.img_dir, self.ann_dir = os.path.join(root, 'Images'), os.path.join(root, 'Annotations')
        self.objects = sorted(d for d in os.listdir(self.ann_dir)
                              if os.path.isdir(os.path.join(self.ann_dir, d)) and not d.startswith('.'))
        self.ref_idx = ref_idx
        self.class_ids = list(range(len(self.objects)))
        self.items = []
        for ci, obj in enumerate(self.objects):
            names = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(self.ann_dir, obj)) if f.endswith('.png'))
            self.items += [(ci, n) for n in names if n != ref_idx]
        print(f'[perseg] {len(self.objects)} objects, {len(self.items)} episodes')

    def __len__(self):
        return len(self.items)

    def _img(self, obj, n):
        for ext in ('.jpg', '.png', '.jpeg'):
            p = os.path.join(self.img_dir, obj, n + ext)
            if os.path.exists(p):
                return Image.open(p).convert('RGB')
        raise FileNotFoundError(os.path.join(self.img_dir, obj, n))

    def _mask(self, obj, n):
        m = np.array(Image.open(os.path.join(self.ann_dir, obj, n + '.png')).convert('L')) > 0
        return torch.tensor(m.astype(np.uint8))

    def __getitem__(self, idx):
        ci, n = self.items[idx]
        obj = self.objects[ci]
        return {'ref_imgs': [self._img(obj, self.ref_idx)], 'ref_masks': [self._mask(obj, self.ref_idx)],
                'tgt_img': self._img(obj, n), 'tgt_mask': self._mask(obj, n),
                'class_id': torch.tensor([ci])}
