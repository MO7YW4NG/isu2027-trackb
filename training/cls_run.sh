#!/bin/bash
# usage: cls_run.sh <gpu> <exp> [cls_train args...]  (run from ISU_ROOT, which holds data_ext/, data/ and runs/)
cd "${ISU_ROOT:-.}" || exit 1
GPU=$1; EXP=$2; shift 2
mkdir -p runs/$EXP
CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 python training/cls_train.py --exp $EXP "$@" > runs/$EXP/stdout.txt 2>&1
echo "EXIT=$?" >> runs/$EXP/stdout.txt
