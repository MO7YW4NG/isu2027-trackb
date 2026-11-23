"""Shared label format, prompt, image preprocessing for ISU Track B (Qwen3.5 + DoRA)."""
import json
import random
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter
import io

FEATS = (
    "driver_gender", "driver_tshirt_color", "driver_emotion", "driver_phone", "driver_safety_belt",
    "passenger_codriver", "passenger_codriver_gender", "passenger_codriver_tshirt_color",
    "passenger_codriver_emotion", "codriver_safety_belt",
    "passenger_rear_seat_left", "passenger_rear_left_gender", "passenger_rear_left_tshirt_color",
    "passenger_rear_left_emotion", "passenger_rear_left_safety_belt",
    "passenger_rear_seat_right", "passenger_rear_right_gender", "passenger_rear_right_tshirt_color",
    "passenger_rear_right_emotion", "passenger_rear_right_safety_belt",
    "phone_codriver_seat", "phone_codriver_seat_color",
    "colabottle_codriver_seat", "colacan_codriver_seat",
    "suitcase", "suitcase_color", "suitcase_location", "suitcase_pose",
    "baby_seat", "baby_seat_orientation", "baby",
)

# Short fixed instruction; the model learns the order. Values only, '-' = not present.
SYSTEM = (
    "You analyse in-car camera images. The camera is at the front looking back; the driver "
    "is on the image right, rear_left is the seat behind the driver (image right), rear_right "
    "is behind the co-driver (image left). Answer every field in this exact order, values only, "
    "space separated, '-' if the seat/object is absent: " + " ".join(FEATS)
)
USER = "Describe the scene."
W, H = 960, 540


def target_text(label):
    return " ".join("-" if label.get(k) is None else str(label[k]).strip().upper() for k in FEATS)


def parse_text(text):
    vals = text.strip().split()
    out = {}
    for k, v in zip(FEATS, vals):
        if v != "-":
            out[k] = v
    return out


def load_image(path):
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.BICUBIC)
    return im


def augment(im, rng: random.Random):
    """Photometric only: no hflip (swaps seats), no hue (t-shirt/suitcase colours)."""
    if rng.random() < 0.8:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.75, 1.5))
    if rng.random() < 0.8:
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.75, 1.3))
    if rng.random() < 0.5:
        im = ImageEnhance.Color(im).enhance(rng.uniform(0.7, 1.3))
    if rng.random() < 0.5:  # white-balance / colour temperature shift (real photos are warmer)
        r, g, b = im.split()
        k = rng.uniform(-0.12, 0.12)
        r = r.point(lambda x: min(255, int(x * (1 + k))))
        b = b.point(lambda x: min(255, int(x * (1 - k))))
        im = Image.merge("RGB", (r, g, b))
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    if rng.random() < 0.5:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=rng.randint(40, 95))
        im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if rng.random() < 0.5:  # small scale/translate jitter, keep geometry roughly fixed
        s = rng.uniform(1.0, 1.08)
        cw, ch = int(W / s), int(H / s)
        x0, y0 = rng.randint(0, W - cw), rng.randint(0, H - ch)
        im = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.BICUBIC)
    return im


def augment_v2(im, rng: random.Random):
    """Stronger capture-robustness augmentation (no hflip, no hue): darker exposure, gamma, small rotation,
    zoom in/out + shift, sensor noise, stronger JPEG and blur. Image is W x H on entry and exit."""
    import numpy as np
    if rng.random() < 0.8:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.45, 1.5))
    if rng.random() < 0.4:
        g = rng.uniform(0.67, 1.6)
        im = im.point(lambda x: int(255 * (x / 255) ** g + 0.5))
    if rng.random() < 0.8:
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.6, 1.4))
    if rng.random() < 0.5:
        im = ImageEnhance.Color(im).enhance(rng.uniform(0.5, 1.5))
    if rng.random() < 0.5:
        r, g_, b = im.split()
        k = rng.uniform(-0.12, 0.12)
        r = r.point(lambda x: min(255, int(x * (1 + k))))
        b = b.point(lambda x: min(255, int(x * (1 - k))))
        im = Image.merge("RGB", (r, g_, b))
    if rng.random() < 0.4:
        im = im.rotate(rng.uniform(-7, 7), resample=Image.BICUBIC, fillcolor=(0, 0, 0))
    u = rng.random()
    if u < 0.35:  # zoom in + shift
        s = rng.uniform(1.0, 1.1)
        cw, ch = int(W / s), int(H / s)
        x0, y0 = rng.randint(0, W - cw), rng.randint(0, H - ch)
        im = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.BICUBIC)
    elif u < 0.55:  # zoom out (black border) + shift
        s = rng.uniform(0.9, 1.0)
        cw, ch = int(W * s), int(H * s)
        c = Image.new("RGB", (W, H))
        c.paste(im.resize((cw, ch), Image.BICUBIC), (rng.randint(0, W - cw), rng.randint(0, H - ch)))
        im = c
    elif u < 0.75:  # pure horizontal shift
        dx = rng.uniform(-0.05, 0.05) * W
        im = im.transform((W, H), Image.AFFINE, (1, 0, -dx, 0, 1, 0), Image.BICUBIC, fillcolor=(0, 0, 0))
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 2.0)))
    if rng.random() < 0.3:
        a = np.asarray(im).astype(np.float32)
        a += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 14), a.shape)
        im = Image.fromarray(a.clip(0, 255).round().astype(np.uint8))
    if rng.random() < 0.5:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=rng.randint(15, 95))
        im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return im


def scenes(root):
    """Return list of (scene_id, image_path, label) for synthetic and real images under root."""
    root = Path(root)
    out = []
    for lp in sorted((root / "labels").glob("*.json")):
        stem = lp.stem
        lab = json.loads(lp.read_text())
        real = root / "real" / f"{stem}_real.jpg"
        if real.exists():
            out.append((stem, real, lab))
        sim = root / "images" / f"{stem}_sim.png"
        if sim.exists():
            out.append((f"{stem}_sim", sim, lab))
    return out


def score(pred, label):
    """Official rule: compare non-null Track B features after str().strip().upper()."""
    exp = {k: str(v).strip().upper() for k, v in label.items() if k in FEATS and v is not None}
    m = {k: str(pred.get(k, "")).strip().upper() == v for k, v in exp.items()}
    return m
