# Closed Questions, Fixed Camera: Fast In-Car Scene Understanding with a Gated Face Expert

Code for the solution of team Mangojump to Track B of the ISU-Challenge at ICSE 2027. The trained weights are on
Hugging Face: [`mangojumptw/isu2027-trackb`](https://huggingface.co/mangojumptw/isu2027-trackb).

## Setup

Python 3.11, PyTorch 2.6 with CUDA 12.4, one GPU with 24 GB or more for training.

```bash
pip install torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers==5.22.1 safetensors pillow numpy scipy opencv-python onnx onnxruntime onnx2torch
# SigLIP2 vision tower of the face expert (pinned revision, kept in fp16 as in the Docker image)
hf download google/siglip2-so400m-patch14-384 config.json preprocessor_config.json model.safetensors \
    --revision e8e487298228002f3d8a82e0cd5c8ea9c567f57f --local-dir models/siglip2
python inference/tools/siglip_fp16.py models/siglip2
```

## Data preparation

Run every command from the repository root. Put the challenge data there as published in the starter kit, and the
starter kit's Track B folder as `starterkit_track_b/` (the evaluation scripts use its scoring code):

```
data/real/sample_000XX_real.jpg        30 labeled real photos (+ labels)
data/images/sample_000XX_sim.png       their paired renders (one is used to check the detector trace)
data_ext/images/, data_ext/labels/     5,000 labeled synthetic renders
data_ext/instance_seg/                 instance segmentations (static ROI only)
```

`splits/split.json` lists the 400 renders held out from training and the 30 real photos; `splits/folds.json` gives
the five folds of the real photos used for cross-validation. Outputs go to `runs/`.

To use the released weights instead of training, download the Hugging Face repository into `weights/`, add the two
SCRFD files built by `face/` (below) to `weights/face/`, and copy `weights/` to `weights_noroi/` without
`roi_keep.json` for the variants that process all patches.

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
python face/face_retrace.py     # SCRFD-10G traced at the 608x1024 letterbox of 16:9 frames -> runs/face_assets/
python inference/tools/aoti_build.py inference runs/aoti_roi autotune                 # backbone, heads, SigLIP2
python inference/tools/aoti_build.py inference runs/aoti_full autotune weights_noroi   # the same without the ROI
```

With the static ROI, `aoti_build.py` exports the backbone and heads in a rewritten form that computes the same products
in fewer kernels (see its docstring); the submitted packages use this form. `ISU_AOTI_FORM=reference` exports the
modules unchanged, the form Table III was measured with.

`face/face_convert.py` and `face/face_retrace.py` need the InsightFace `buffalo_l` pack in `~/.insightface/models/buffalo_l/` (see the license
note below).

## Inference

`inference/` holds the submitted system (`system.py`) and its `Dockerfile`, built on the challenge base image. Put the
Hugging Face files in `weights/` and the two SCRFD TorchScript files from `runs/face_assets/` in `weights/face/`; `system.py` falls back to the
uncompiled modules if no AOTInductor packages are given.

## Evaluation

The stress tests and the ablation of Fig. 4 were run with the earlier system revision kept as `eval/system_v7.py`
(the face expert on every frame, no gate), the latency table (Table III) with the submitted `inference/system.py`.
Both read the Hugging Face files and the SCRFD files from `weights/` and, for the variants without the static ROI,
from `weights_noroi/` (the same files without `roi_keep.json`).

```bash
python eval/stress_abl.py d2l                # ablation rows with the milder Stage 2 augmentation
python eval/stress_abl.py aug2               # ablation rows with the final recipe (Fig. 4)
python eval/stress_roi.py                    # the same system with the static ROI
python eval/cv_seed_eval.py --fold_seed 7    # another fold assignment of the real photos
python eval/abl_analyze.py runs/stress_abl_d2l/rows.json runs/stress_abl_aug2/rows.json
# Table III: backbone and heads in the reference form, SigLIP2 package rebuilt on the measuring host (g++ 9 has no
# -march=x86-64-v3), then three fresh processes per configuration on an otherwise idle GPU
ISU_AOTI_FORM=reference python inference/tools/aoti_build.py inference runs/aoti_roi autotune weights bb,heads
python aot/aoti_build_vis.py inference runs/aoti_roi 1 native
for i in 1 2 3; do for c in eager_full eager_roi aot_full aot_roi; do python eval/lat_rep.py $c; done; done
```

`eval/stress_conds.py` defines the 31 capture perturbations.

## License

The code and the weights are released under the Apache License 2.0 (see `LICENSE`). Third-party models keep their own
licenses: DINOv2 (`facebook/dinov2-large`) and SigLIP2 (`google/siglip2-so400m-patch14-384`) are Apache-2.0; the
SCRFD-10G detector from InsightFace `buffalo_l` is for non-commercial research only and is therefore not
redistributed here.
