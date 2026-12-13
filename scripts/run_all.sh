#!/usr/bin/env bash
# One-shot evaluation of ReFoCus on all 16 benchmarks and folds.   Usage: bash scripts/run_all.sh [num_gpus]
GPUS=${1:-1}
declare -A FOLDS=( [lvis]="0 1 2 3 4 5 6 7 8 9" [coco]="0 1 2 3" [pascal5i]="0 1 2 3" [fss1000]="0" [suim]="0"
  [isaid]="0 1 2" [deepglobe]="0" [paco_part]="0 1 2 3" [pascal_part]="0 1 2 3" [celebamask]="0" [permis]="0"
  [perseg]="0" [davis2016]="0" [davis2017]="0" [usis10k]="0" [spair_seg]="0" )
for ds in lvis coco pascal5i fss1000 suim isaid deepglobe paco_part pascal_part celebamask permis perseg \
          davis2016 davis2017 usis10k spair_seg; do
  for f in ${FOLDS[$ds]}; do
    torchrun --nproc_per_node=$GPUS inference_refocus.py --dataset $ds --fold $f --exp-name refocus-${ds}${f}
  done
done
