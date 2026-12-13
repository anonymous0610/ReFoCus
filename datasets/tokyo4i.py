"""Tokyo Multi-Spectral-4i (Bao et al., 2021: visible + thermal few-shot segmentation, from MFNet's Tokyo
Multi-Spectral data): 16 classes, 4 folds of 4 test classes (fold f: classes 4f+1 .. 4f+4).
Protocol as in the public RGB-T few-shot code that evaluates on it (HMFENet, dataset_mask_val.py):
  the query list is Binary_map/split<f>.txt (lines 'name  class'); it is repeated three times (2nd and 3rd copy
  shuffled) and cut to 500 episodes; the support is a random other image containing the class
  (Binary_map/<class>.txt); masks are Binary_map/<class>/<name>.
ONLY the RGB image is used (<name>_rgb.png); the thermal image (<name>_th.png) is ignored, since INSID3 and
DINOv3 take RGB input - the same choice PerSAM made on this benchmark.
The dataset has no public download; place it under --data-root as:
  Tokyo4i/seperated_images/<name>_rgb.png (and _th.png), Tokyo4i/Binary_map/split{0..3}.txt,
  Tokyo4i/Binary_map/{1..16}.txt, Tokyo4i/Binary_map/{1..16}/<name>
"""

import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class Tokyo4i(Dataset):
    def __init__(self, args, n_episodes=500):
        root = os.path.join(args.data_root, 'Tokyo4i')
        self.img_dir, self.map_dir = os.path.join(root, 'seperated_images'), os.path.join(root, 'Binary_map')
        self.shots = args.shots
        queries = []
        with open(os.path.join(self.map_dir, f'split{args.fold}.txt')) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    queries.append((parts[0], int(parts[1])))
        rng = np.random.default_rng(args.seed if hasattr(args, 'seed') else 0)
        lst = list(queries)
        for _ in range(2):                                                   # 2nd and 3rd copy, shuffled
            perm = rng.permutation(len(queries))
            lst += [queries[i] for i in perm]
        self.items = lst[:n_episodes]
        self.class_ids = [args.fold * 4 + i for i in range(4)]               # 0-based ids of the 4 test classes
        self.byclass = {}
        for c in sorted({c for _, c in self.items}):
            with open(os.path.join(self.map_dir, f'{c}.txt')) as f:
                self.byclass[c] = [l.split()[0] for l in f if l.strip()]
        print(f'[tokyo4i] fold {args.fold}: {len(self.items)} episodes, classes {sorted(self.byclass)}')

    def __len__(self):
        return len(self.items)

    def _img(self, name):
        return Image.open(os.path.join(self.img_dir, name.replace('.png', '_rgb.png'))).convert('RGB')

    def _mask(self, name, c):
        m = np.array(Image.open(os.path.join(self.map_dir, str(c), name)).convert('L')) > 0
        return torch.tensor(m.astype(np.uint8))

    def __getitem__(self, idx):
        name, c = self.items[idx]
        pool = self.byclass[c]
        refs = []
        while len(refs) < self.shots:
            r = pool[np.random.randint(len(pool))]
            if r != name and r not in refs:
                refs.append(r)
        return {'ref_imgs': [self._img(r) for r in refs], 'ref_masks': [self._mask(r, c) for r in refs],
                'tgt_img': self._img(name), 'tgt_mask': self._mask(name, c),
                'class_id': torch.tensor([c - 1])}
