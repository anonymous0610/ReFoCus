# ReFoCus: Reference-Guided Content Reweighting for In-Context Segmentation

Training-free in-context segmentation with a single frozen DINOv3 backbone. Given one (or a few) annotated reference
images, ReFoCus segments the same concept in a target image. It builds on INSID3 and adds position-free content
reweighting (PCR), a centered seed ranking, soft backward matching, multi-seed aggregation and a zoomed second pass.

ReFoCus has no trained weights of its own: it only uses the pretrained DINOv3 backbone.

## 1. Installation

Tested with Python 3.10 and PyTorch 2.x on Linux with CUDA GPUs.

```bash
conda create -n refocus python=3.10 -y
conda activate refocus
# PyTorch: use the command for your CUDA version from https://pytorch.org/get-started/locally/
pip install torch==2.14.1 torchvision==0.29.1   # tested versions (CUDA 12.6)
pip install -r requirements.txt
```

## 2. DINOv3 backbone

The DINOv3 ViT-L/16 weights are distributed by Meta under the DINOv3 license and are not part of this repository.
Request access through the official repository (https://github.com/facebookresearch/dinov3), download the ViT-L/16
checkpoint and place it at:

```
pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
```

The model code is loaded with `torch.hub` from `facebookresearch/dinov3` on first use (internet access needed once;
it is cached afterwards).

## 3. Datasets

Datasets cannot be redistributed here. Download each benchmark from its official source and place it under `data/`
(or pass `--data-root`). The splits, folds and episode sampling follow INSID3.

| Benchmark | `--dataset` | Folds |
|---|---|---|
| LVIS-92^i | `lvis` | 0-9 |
| COCO-20^i | `coco` | 0-3 |
| PASCAL-5^i | `pascal5i` | 0-3 |
| FSS-1000 | `fss1000` | 0 |
| SUIM | `suim` | 0 |
| iSAID-5^i | `isaid` | 0-2 |
| DeepGlobe | `deepglobe` | 0 |
| PACO-Part | `paco_part` | 0-3 |
| PASCAL-Part | `pascal_part` | 0-3 |
| CelebAMask-HQ | `celebamask` | 0 |
| PerMIS | `permis` | 0 |
| PerSeg | `perseg` | 0 |
| DAVIS 2016 | `davis2016` | 0 |
| DAVIS 2017 | `davis2017` | 0 |
| USIS10K | `usis10k` | 0 |
| SPair-Seg | `spair_seg` | 0 |
| ISIC (five-shot) | `isic` | 0 |
| Chest X-ray (five-shot) | `lung` | 0 |

For the benchmarks shared with INSID3, follow INSID3's data preparation instructions. The others come from their
official releases: CelebAMask-HQ, PerSeg (released with PerSAM), DAVIS 2016/2017 (https://davischallenge.org,
validation sets), USIS10K, and SPair-71k (https://cvlab.postech.ac.kr/research/SPair-71k/).

**SPair-Seg** is built on the fly from SPair-71k: each pair of the official test split is one episode, the source
image with its object mask is the reference, and the target image is segmented. Only the original SPair-71k download
is needed.

**Shared mean for the centered seed ranking.** ReFoCus subtracts a mean feature computed once from 200 unlabeled
COCO 2014 training images (`data/COCO2014/train2014/`, the same images used by COCO-20^i). It is cached in
`output/cache/` after the first run.

## 4. Running ReFoCus

All hyperparameters are fixed defaults (listed in the supplementary material), so a run only needs the benchmark:

```bash
# one GPU
python inference_refocus.py --dataset coco --fold 0 --exp-name refocus-coco0

# several GPUs
torchrun --nproc_per_node=3 inference_refocus.py --dataset coco --fold 0 --exp-name refocus-coco0

# five-shot
torchrun --nproc_per_node=3 inference_refocus.py --dataset coco --fold 0 --shots 5 --exp-name refocus-coco0-5shot
```

Each run writes `output/<exp-name>_<date>/log.txt`, ending with the mIoU. Add `--save-episodes` to also write
per-episode results (`episodes.csv`). For benchmarks with folds, the reported result is the mean over folds.

To evaluate all 16 benchmarks and folds:

```bash
bash scripts/run_all.sh 3     # number of GPUs
```

## Code structure

```
inference_refocus.py    evaluation script
opts.py                 command-line options
models/refocus.py       ReFoCus
models/insid3.py        INSID3 (unchanged)
models/__init__.py      backbone and model construction
datasets/               benchmark loaders
utils/                  clustering, CRF refinement, metrics, data helpers
```

## Acknowledgements

This code builds on INSID3. Files derived from it keep their original license (see `LICENSE`).
