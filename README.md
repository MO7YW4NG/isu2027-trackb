# Closed Questions, Fixed Camera: Fast In-Car Scene Understanding with a Gated Face Expert

Code for the solution of team Mangojump to Track B of the ISU-Challenge at ICSE 2027. The trained weights are on
Hugging Face: [`mangojumptw/isu2027-trackb`](https://huggingface.co/mangojumptw/isu2027-trackb).

## Setup

Python 3.11, PyTorch 2.6 with CUDA 12.4, one GPU with 24 GB or more for training.

```bash
pip install torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers==5.22.1 safetensors pillow numpy scipy opencv-python onnx onnxruntime onnx2torch
```

## Data preparation

Run every command from the repository root. Put the challenge data there as published in the starter kit, and the
starter kit's Track B folder as `starterkit_track_b/` (the evaluation scripts use its scoring code):

```
data/real/sample_000XX_real.jpg        30 labelled real photos (+ labels)
data_ext/images/, data_ext/labels/     5,000 labelled synthetic renders
data_ext/instance_seg/                 instance segmentations (static ROI only)
```

`splits/split.json` lists the 400 renders held out from training and the 30 real photos; `splits/folds.json` gives
the five folds of the real photos used for cross-validation. Outputs go to `runs/`.

## Training

```bash
# Stage 1: renders only, 8 epochs
bash training/cls_run.sh 0 cls_d2l_syn_e8
# Stage 2: renders + real photos for 1 epoch (final model, all 30 real photos)
bash training/cls_run.sh 0 ft_aug2_all --init runs/cls_d2l_syn_e8/model.pt --real_all 1 --epochs 1 \
    --lr 5e-6 --head_lr 1e-4 --warmup 50 --real_rep 10 --gc 1 --aug 2
# Stage 2 per fold (cross-validation models for the evaluation below)
bash training/cls_ft_folds.sh 0 ft_aug2 runs/cls_d2l_syn_e8/model.pt --gc 1 --aug 2
# the same with the milder augmentation (ablation rows before capture-oriented augmentation)
bash training/cls_run.sh 0 ft_d2l_all --init runs/cls_d2l_syn_e8/model.pt --real_all 1 --epochs 1 \
    --lr 5e-6 --head_lr 1e-4 --warmup 50 --real_rep 10 --gc 1 --aug 1
bash training/cls_ft_folds.sh 0 ft_d2l runs/cls_d2l_syn_e8/model.pt --gc 1 --aug 1
```

`inference/tools/export.py` turns a checkpoint into the `model.safetensors` and `meta.json` that the system loads.

## Static ROI, face expert and compilation

```bash
python roi/roi_mask.py          # coverage of the training instance segmentations -> runs/roi/cover.npy
python roi/make_roi_keep.py     # dilation + real-camera boxes -> runs/roi/roi_keep.json
python face/face_convert.py     # SCRFD-10G to TorchScript and SigLIP2 text prototypes -> runs/face_assets/
python inference/tools/aoti_build.py inference runs/aoti_roi autotune                 # backbone, heads, SigLIP2
python inference/tools/aoti_build.py inference runs/aoti_full autotune weights_noroi   # the same without the ROI
python aot/aoti_build_vis.py inference runs/aoti_roi 2                                 # SigLIP2 for two face crops
```

`face/face_convert.py` needs the InsightFace `buffalo_l` pack in `~/.insightface/models/buffalo_l/` (see the licence
note below).

## Inference

`inference/` holds the submitted system (`system.py`) and its `Dockerfile`, built on the challenge base image. Put the
Hugging Face files in `weights/` and the SCRFD TorchScript files in `weights/face/`; `system.py` falls back to the
uncompiled modules if no AOTInductor packages are given.

## Evaluation

The robustness and latency results of the paper were produced with the two system revisions kept in `eval/`
(`system_v7.py` for the stress tests, `system_v8.py` for latency), which load the same weights. They read the
Hugging Face files from `weights/` and, for the variants without the static ROI, from `weights_noroi/` (the same
files without `roi_keep.json`).

```bash
python eval/stress_abl.py d2l                # ablation rows with the milder Stage 2 augmentation
python eval/stress_abl.py aug2               # ablation rows with the final recipe (Fig. 4)
python eval/stress_roi.py                    # the same system with the static ROI
python eval/cv_seed_eval.py --fold_seed 7    # another fold assignment of the real photos
python eval/abl_analyze.py runs/stress_abl_d2l/rows.json runs/stress_abl_aug2/rows.json
for c in eager_full eager_roi aot_full aot_roi; do python eval/lat_rep.py $c; done   # Table III
```

`eval/stress_conds.py` defines the 31 capture perturbations.

## Licence

The code and the weights are released under the Apache License 2.0 (see `LICENSE`). Third-party models keep their own
licences: DINOv2 (`facebook/dinov2-large`) and SigLIP2 (`google/siglip2-so400m-patch14-384`) are Apache-2.0; the
SCRFD-10G detector from InsightFace `buffalo_l` is for non-commercial research only and is therefore not
redistributed here.
