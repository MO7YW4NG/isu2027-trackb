# ISU-Challenge 2027, Track B: artifact

Code for the paper "Closed Questions, Fixed Camera: Fast In-Car Scene Understanding with a Gated Face Expert"
(team Mangojump). The trained weights are in the Hugging Face repository `mangojumptw/isu2027-trackb`.

> Status: private working copy. The scripts are the versions used for the paper; some still read intermediate run
> folders and need cleaning before release.

## Layout

| Folder | Contents |
|---|---|
| `inference/` | `system.py` (the submitted system), `Dockerfile`, `requirements.txt`, `tools/` (weight export, fp16 SigLIP, AOTInductor build) |
| `training/` | `cls_train.py` (Stage 1 and Stage 2), `common.py` (labels, augmentation, scoring), `cls_run.sh`, `cls_ft_folds.sh` (5-fold Stage 2) |
| `roi/` | `roi_mask.py` (static ROI from the training instance segmentations) |
| `aot/` | `aoti_build_vis.py` (SigLIP vision tower package) |
| `face/` | `face_convert.py` (SCRFD to TorchScript, text prototypes) |
| `eval/` | stress perturbations (`stress_conds.py`), ablation and ROI stress runs, multi-seed CV, latency (Table III) |
| `splits/` | `split.json` (400 held-out renders, 30 real photos), `folds.json` (5 folds of the real photos, seed 1234) |

All scripts read the data from `$ISU_ROOT` (default: the current folder), laid out as in the challenge starter kit
(`data/`, `data_ext/`), and write to `$ISU_ROOT/runs/`.

## Third-party models

- DINOv2-L/14 (`facebook/dinov2-large`) and SigLIP2-So400m (`google/siglip2-so400m-patch14-384`), Apache-2.0,
  downloaded from Hugging Face.
- SCRFD-10G from the InsightFace `buffalo_l` pack. Its licence allows non-commercial research only, so it is **not**
  redistributed here: download `buffalo_l` from InsightFace and run `face/face_convert.py`.

## Licence

TODO
