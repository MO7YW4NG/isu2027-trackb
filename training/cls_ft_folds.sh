#!/bin/bash
# usage: cls_ft_folds.sh <gpu> <tag> <init_ckpt> [extra args]  : 5 real folds, short fine-tune from init
cd "${ISU_ROOT:-.}" || exit 1
GPU=$1; TAG=$2; INIT=$3; shift 3
while [ ! -f "$INIT" ]; do sleep 30; done
for f in 0 1 2 3 4; do
  bash training/cls_run.sh $GPU ${TAG}_f$f --init $INIT --real_folds 5 --fold $f --epochs 1 --lr 5e-6 --head_lr 1e-4 --warmup 50 --real_rep 10 "$@"
done
echo ALLDONE > runs/${TAG}_done.txt
