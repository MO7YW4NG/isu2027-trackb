"""Capture perturbations shared by the stress tests (copied verbatim from stress_roi.py)."""
import hashlib, io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


# ---- perturbations (s = width / 960 so pixel-scale ops are resolution relative) ----
def _seed(stem, name):
    return int(hashlib.md5(f"{stem}|{name}".encode()).hexdigest()[:8], 16)


def resize(f):
    return lambda im, st: im.resize((round(im.width * f), round(im.height * f)), Image.BICUBIC)


def jpeg(q):
    def g(im, st):
        b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0)
        return Image.open(b).convert("RGB")
    return g


def enh(cls, f):
    return lambda im, st: cls(im).enhance(f)


def wb(r, b):
    def g(im, st):
        a = np.asarray(im).astype(np.float32)
        a[..., 0] *= r; a[..., 2] *= b
        return Image.fromarray(a.clip(0, 255).round().astype(np.uint8))
    return g


def gamma(gm):
    def g(im, st):
        a = np.asarray(im).astype(np.float32) / 255
        return Image.fromarray((255 * a ** gm).clip(0, 255).round().astype(np.uint8))
    return g


def blur(r):
    return lambda im, st: im.filter(ImageFilter.GaussianBlur(r * im.width / 960))


def noise(sd):
    def g(im, st):
        rng = np.random.default_rng(_seed(st, f"noise{sd}"))
        a = np.asarray(im).astype(np.float32) + rng.normal(0, sd, (im.height, im.width, 3))
        return Image.fromarray(a.clip(0, 255).round().astype(np.uint8))
    return g


def sharpen(im, st):
    return im.filter(ImageFilter.UnsharpMask(radius=2 * im.width / 960, percent=150, threshold=2))


def rot(d):
    return lambda im, st: im.rotate(d, resample=Image.BICUBIC, fillcolor=(0, 0, 0))


def zoom(f):  # f > 0: crop f of each side (zoom in); f < 0: pad |f| black border (zoom out)
    def g(im, st):
        W, H = im.size
        if f > 0:
            dx, dy = round(W * f), round(H * f)
            return im.crop((dx, dy, W - dx, H - dy)).resize((W, H), Image.BICUBIC)
        dx, dy = round(W * -f), round(H * -f)
        c = Image.new("RGB", (W + 2 * dx, H + 2 * dy)); c.paste(im, (dx, dy))
        return c.resize((W, H), Image.BICUBIC)
    return g


def shift(fx):
    return lambda im, st: im.transform(im.size, Image.AFFINE, (1, 0, -fx * im.width, 0, 1, 0), Image.BICUBIC,
                                       fillcolor=(0, 0, 0))


def aspect43(im, st):  # same content, stored as 4:3 (horizontal squeeze)
    return im.resize((round(im.height * 4 / 3), im.height), Image.BICUBIC)


def phone(im, st):  # different camera: lower res + warm WB + sensor noise + JPEG
    im = resize(0.67)(im, st); im = wb(1.08, 0.92)(im, st); im = noise(5)(im, st)
    return jpeg(40)(im, st)


CONDS = {
    "clean": lambda im, st: im,
    "res_0.67": resize(0.67), "res_0.5": resize(0.5), "res_0.33": resize(0.33),
    "jpeg_50": jpeg(50), "jpeg_25": jpeg(25), "jpeg_10": jpeg(10),
    "bright_0.5": enh(ImageEnhance.Brightness, 0.5), "bright_0.7": enh(ImageEnhance.Brightness, 0.7),
    "bright_1.4": enh(ImageEnhance.Brightness, 1.4), "gamma_1.5": gamma(1.5), "gamma_0.67": gamma(0.67),
    "contrast_0.6": enh(ImageEnhance.Contrast, 0.6), "contrast_1.4": enh(ImageEnhance.Contrast, 1.4),
    "sat_0.5": enh(ImageEnhance.Color, 0.5), "sat_1.5": enh(ImageEnhance.Color, 1.5),
    "wb_warm": wb(1.12, 0.88), "wb_cool": wb(0.88, 1.12),
    "blur_1": blur(1), "blur_2": blur(2), "noise_8": noise(8), "noise_16": noise(16), "sharpen": sharpen,
    "rot_+3": rot(3), "rot_-3": rot(-3), "rot_+6": rot(6),
    "zoom_in_5": zoom(0.05), "zoom_out_5": zoom(-0.05), "shift_+4": shift(0.04), "shift_-4": shift(-0.04),
    "aspect_4x3": aspect43, "phone_combo": phone,
}
