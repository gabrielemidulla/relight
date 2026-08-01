from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

# Allow `python src/handler.py` and Docker CMD to resolve the package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import runpod

from relight.defaults import (
    DEFAULT_GUIDANCE,
    DEFAULT_MAX_SIDE,
    DEFAULT_SEED,
    DEFAULT_STEPS,
)
from relight.images import decode_image, encode_jpeg
from relight.pipeline import RelightPipeline
from relight.presets import DEFAULT_SHADOWS, build_prompt

# Load once per worker (warm container reuses this).
PIPELINE = RelightPipeline()


def _collect_images(job_input: dict) -> list[Any]:
    """Accept single or batch base64 only: image / images. URL fields are ignored."""
    items: list[Any] = []
    if "images" in job_input and job_input["images"] is not None:
        items.extend(job_input["images"])
    if "image" in job_input and job_input["image"] is not None:
        items.append(job_input["image"])
    return items


def _progress(job: dict, message: str) -> None:
    print(f"[progress] {message}", flush=True)
    try:
        runpod.serverless.progress_update(job, message)
    except Exception as exc:  # noqa: BLE001 — progress is best-effort
        print(f"[progress] update failed: {exc}", flush=True)


def handler(job: dict) -> dict:
    job_input = job.get("input") or {}
    items = _collect_images(job_input)
    if not items:
        return {"error": "Provide 'image' or 'images' as base64 (data-URL prefix optional)."}

    try:
        prompt = build_prompt(job_input.get("shadows", DEFAULT_SHADOWS))
    except ValueError as exc:
        return {"error": str(exc)}
    max_side = int(job_input.get("max_side", DEFAULT_MAX_SIDE))
    jpeg_quality = int(job_input.get("jpeg_quality", 92))

    outputs: list[str] = []
    n = len(items)
    t_job = time.perf_counter()

    def on_stage(msg: str) -> None:
        _progress(job, msg)

    # Ensure weights are resident before the first image (covers cold workers).
    _progress(job, "Loading models")
    PIPELINE.load(on_stage=on_stage)

    for i, item in enumerate(items, 1):
        prefix = f"[{i}/{n}]"
        _progress(job, f"{prefix} Decoding input")
        try:
            image = decode_image(item)
        except (TypeError, ValueError) as exc:
            return {"error": f"{prefix} invalid image: {exc}"}
        result = PIPELINE.process(
            image,
            prompt=prompt,
            max_side=max_side,
            steps=DEFAULT_STEPS,
            guidance=DEFAULT_GUIDANCE,
            seed=DEFAULT_SEED,
            on_stage=lambda msg, p=prefix: on_stage(f"{p} {msg}"),
        )
        _progress(job, f"{prefix} Encoding JPEG")
        outputs.append(encode_jpeg(result["image"], quality=jpeg_quality))

    elapsed = time.perf_counter() - t_job
    _progress(job, f"Done ({n} image(s) in {elapsed:.1f}s)")

    out: dict[str, Any] = {"images": outputs, "count": len(outputs)}
    # Convenience for single-image jobs
    if len(outputs) == 1:
        out["image"] = outputs[0]
    return out


# Lazy load by default (scale-to-zero friendly). Set EAGER_LOAD=1 only with workersMin>=1.
if os.environ.get("EAGER_LOAD", "").strip().lower() in {"1", "true", "yes"}:
    print("Worker boot: EAGER_LOAD=1 | preparing FLUX...", flush=True)
    PIPELINE.load()
    print("Worker boot: ready", flush=True)
else:
    print("Worker boot: lazy load (model loads on first job)", flush=True)

runpod.serverless.start({"handler": handler})
