FROM isu-challenge-base

# Same transformers version as used for training; torch / torchvision stay the base image's versions.
COPY requirements.txt tools/siglip_fp16.py /opt/isu-sub/
RUN python -m pip install -c /opt/isu/constraints.txt -r /opt/isu-sub/requirements.txt

# SigLIP2-So400m (Apache-2.0), pinned revision, downloaded at build time (the evaluation is offline). Only the
# config, the image-preprocessor config and the weights are needed. Only the vision tower is kept, stored in fp16
# (the dtype it runs in), so the run-time load reads less (text embeddings are precomputed).
RUN hf download google/siglip2-so400m-patch14-384 config.json preprocessor_config.json model.safetensors \
      --revision e8e487298228002f3d8a82e0cd5c8ea9c567f57f --local-dir /opt/models/siglip2 \
 && echo "9f4f4a49f908ef0c979bce8ff5a5c0e88882dc6c5dc4304387cbbd152558e2c2  /opt/models/siglip2/model.safetensors" \
      | sha256sum -c - \
 && python /opt/isu-sub/siglip_fp16.py /opt/models/siglip2 \
 && test -f /opt/models/siglip2/config.json && test -f /opt/models/siglip2/preprocessor_config.json \
 && rm -rf /opt/models/siglip2/.cache "$HF_HOME/xet" "$HF_HOME/hub" \
 && chmod -R a+rX /opt/models \
 && du -sh /opt/models/siglip2

# Fine-tuned DINOv2-L + heads (backbone Linear/Conv tensors stored in bf16, the dtype they run in; the rest fp32),
# label vocabulary, and the face-expert assets
# (face/scrfd_10g.ts: InsightFace buffalo_l SCRFD-10G detector as TorchScript; face/face_text.json).
COPY --chmod=755 weights/ /opt/weights/
# The weights travel gzip-compressed (submission size limit); restored here to the exact file system.py loads.
RUN gunzip /opt/weights/model.safetensors.gz \
 && echo "c722cb861f146791242e6d0f6fd5094b6904ada6023ac0472f1ecc1d1dc19452  /opt/weights/model.safetensors" \
      | sha256sum -c - \
 && chmod 755 /opt/weights/model.safetensors

# AOTInductor packages (bb / heads / SigLIP vision) compiled ahead of time from the modules above (tools/aoti_build.py,
# torch 2.6.0+cu124 = the base image's torch, sm_86 cubins that also run on sm_89); system.py falls back to the eager
# modules if they cannot be loaded.
COPY --chmod=755 aoti/ /opt/aoti/
# The same packages unpacked once here; system.py loads the shared objects in place, so nothing is unpacked into /tmp
# at load time (the .pt2 files stay as the fallback).
RUN python -c "import pathlib, zipfile; [zipfile.ZipFile(p).extractall(f'/opt/aoti_x/{p.stem}') for p in pathlib.Path('/opt/aoti').glob('*.pt2')]" \
 && chmod -R a+rX /opt/aoti_x \
 && ls /opt/aoti_x/*/data/aotinductor/model/*.so

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ISU_WEIGHTS=/opt/weights ISU_SIGLIP=/opt/models/siglip2 ISU_AOTI=/opt/aoti \
    ISU_AOTI_X=/opt/aoti_x
