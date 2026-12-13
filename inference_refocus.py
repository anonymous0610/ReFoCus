"""ReFoCus: in-context segmentation inference (one or several GPUs with torchrun)."""

import argparse
import csv
import datetime
import os
import random
import sys
import time
from os.path import join

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import opts
from datasets import build_dataset
from datasets.celebamaskhq import CelebAMaskHQ
from datasets.davis2016 import DAVIS2016
from datasets.davis2017 import DAVIS2017
from datasets.deepglobe import DeepGlobe
from datasets.fss1000 import FSS1000
from datasets.pascal5i import Pascal5i
from datasets.perseg import PerSeg
from datasets.spair_seg import SPairSeg
from datasets.usis10k import USIS10K
from models.refocus import build_refocus_from_args
from utils.metrics import Evaluator, AverageMeter
from utils.metrics_extra import GenericMeter

EXTRA_DATASETS = {'fss1000': FSS1000, 'pascal5i': Pascal5i, 'usis10k': USIS10K, 'davis2016': DAVIS2016,
                  'davis2017': DAVIS2017, 'celebamask': CelebAMaskHQ, 'deepglobe': DeepGlobe, 'perseg': PerSeg,
                  'spair_seg': SPairSeg}


def setup_distributed(args):
    """Read torchrun's environment and give each process its own GPU."""
    args.world_size = int(os.environ.get('WORLD_SIZE', 1))
    args.rank = int(os.environ.get('RANK', 0))
    if args.world_size > 1:
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        args.device = f'cuda:{local_rank}'
        dist.init_process_group(backend='nccl', timeout=datetime.timedelta(hours=3))
    if args.rank != 0:
        sys.stdout = open(os.devnull, 'w')                               # only process 0 prints


def broadcast_from_main(value):
    if dist.is_available() and dist.is_initialized():
        holder = [value]
        dist.broadcast_object_list(holder, src=0)
        value = holder[0]
    return value


def main(args):
    print(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    log_file = join(args.output_dir, 'log.txt') if args.rank == 0 else os.devnull
    with open(log_file, 'w') as fp:
        fp.write(' '.join(sys.argv) + '\n' + str(vars(args)) + '\n\n')

    model = build_refocus_from_args(args)
    model.to(args.device)
    model.eval()
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')

    start = time.time()
    miou = evaluate(args, model, log_file)
    print(f'Total inference time: {time.time() - start:.1f}s')
    return miou


def evaluate(args, model, log_file):
    ds = EXTRA_DATASETS[args.dataset](args) if args.dataset in EXTRA_DATASETS else build_dataset(args.dataset, args=args)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=lambda x: x[0])
    if args.dataset in EXTRA_DATASETS:
        meter = GenericMeter(ds.class_ids, device=args.device)
    else:
        meter = AverageMeter(args.dataset, ds.class_ids, device=args.device)
    rows = []

    pbar = tqdm(loader, ncols=80, disable=args.rank != 0)
    for idx, batch in enumerate(pbar):
        # all processes draw the same episodes in the same order; each segments every world_size-th one
        if idx % args.world_size != args.rank:
            continue
        for i in range(len(batch['ref_imgs'])):
            model.set_reference(batch['ref_imgs'][i], batch['ref_masks'][i])
        model.set_target(batch['tgt_img'])
        pred_mask = model.segment()

        tgt_mask = F.interpolate(batch['tgt_mask'].unsqueeze(0).unsqueeze(0).float(),
                                 size=pred_mask.shape, mode='nearest').squeeze(0).squeeze(0) > 0.5
        area_inter, area_union = Evaluator.classify_prediction(pred_mask, tgt_mask,
                                                               tgt_ignore_idx=batch.get('tgt_ignore_idx'))
        meter.update(area_inter, area_union, batch['class_id'].to(args.device))

        if args.save_episodes:
            fi, fu = float(area_inter[1, 0]), float(area_union[1, 0])
            meas = getattr(model, '_last_measures', {})
            rows.append({'episode': idx, 'class_id': int(batch['class_id']), 'fg_inter': fi, 'fg_union': fu,
                         'iou': fi / fu if fu > 0 else float('nan'),
                         'pred_area': float(pred_mask.float().mean()), 'gt_area': float(tgt_mask.float().mean()),
                         'zoomed': meas.get('zoomed', float('nan')), 'n_seeds': meas.get('n_seeds', float('nan'))})
        if (idx + 1) % 50 == 0:
            pbar.set_description(f'mIoU: {meter.compute_iou()[0]:.1f}')

    if args.world_size > 1:                                              # combine results from all GPUs
        dist.all_reduce(meter.intersection_buf, op=dist.ReduceOp.SUM)
        dist.all_reduce(meter.union_buf, op=dist.ReduceOp.SUM)
        if args.save_episodes:
            gathered = [None] * args.world_size
            dist.all_gather_object(gathered, rows)
            rows = [r for part in gathered for r in part]
    if args.save_episodes and args.rank == 0 and rows:
        rows.sort(key=lambda r: r['episode'])
        with open(join(args.output_dir, 'episodes.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    miou = meter.compute_iou()[0].item()
    print(f'mIoU = {miou:.1f}')
    with open(log_file, 'a') as fp:
        fp.write(f'mIoU = {miou:.1f}\n')
    return miou


if __name__ == '__main__':
    parser = argparse.ArgumentParser('ReFoCus inference', parents=[opts.get_args_parser()])
    args = parser.parse_args()
    setup_distributed(args)
    stamp = broadcast_from_main(datetime.datetime.now().strftime('%m%d_%H%M'))
    args.output_dir = join(args.output_dir, f'{args.exp_name}_{stamp}')
    os.makedirs(args.output_dir, exist_ok=True)
    main(args)
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
