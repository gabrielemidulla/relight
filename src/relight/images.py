from __future__ import annotations

import base64
import io

from PIL import Image


def decode_image(data: str) -> Image.Image:
    if not isinstance(data, str):
        raise TypeError("image must be a base64 string")
    data = data.strip()
    if data.startswith("http://") or data.startswith("https://"):
        raise ValueError("image URLs are not accepted; send base64 only")
    if "," in data and data.lower().startswith("data:"):
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data, validate=False)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def encode_jpeg(img: Image.Image, quality: int = 92) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def resize_multiple(img: Image.Image, max_side: int = 768, multiple: int = 16) -> Image.Image:
    w, h = img.size
    scale = max_side / max(w, h)
    nw = max(multiple, int(round(w * scale / multiple) * multiple))
    nh = max(multiple, int(round(h * scale / multiple) * multiple))
    return img.resize((nw, nh), Image.LANCZOS)
