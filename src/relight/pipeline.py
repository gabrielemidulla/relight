from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image

from .defaults import (
    DEFAULT_GUIDANCE,
    DEFAULT_MAX_SIDE,
    DEFAULT_MODEL_ID,
    DEFAULT_PROMPT,
    DEFAULT_SEED,
    DEFAULT_STEPS,
)
from .images import resize_multiple

StageFn = Optional[Callable[[str], None]]


def resolve_model_path(explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    model_dir = os.environ.get("MODEL_DIR")
    if model_dir and Path(model_dir).exists():
        return model_dir
    return os.environ.get("MODEL_ID") or DEFAULT_MODEL_ID


class RelightPipeline:
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = resolve_model_path(model_path)
        self.pipe = None

    def load(self, on_stage: StageFn = None) -> None:
        def stage(msg: str) -> None:
            print(msg, flush=True)
            if on_stage:
                on_stage(msg)

        if self.pipe is not None:
            return

        # Do NOT patch Triton: SDNQ kernels need newer Triton APIs than the
        # PyTorch 2.6 image ships (3.2). Leaving Triton broken on purpose makes
        # SDNQ fall back to Eager matmul at import time (stable on 4090).
        from sdnq import SDNQConfig  # noqa: F401
        from diffusers import Flux2KleinPipeline

        stage(f"Loading FLUX.2 Klein from {self.model_path}")
        t0 = time.perf_counter()
        pipe = Flux2KleinPipeline.from_pretrained(self.model_path, dtype=torch.bfloat16)
        stage("SDNQ will use Eager matmul if Triton is incompatible (expected on this image)")

        # 24GB+ can keep weights on GPU; 12GB cards need CPU offload.
        vram_gb = 0.0
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
        if vram_gb >= 20:
            stage(f"Moving pipeline to CUDA (VRAM≈{vram_gb:.1f}GB)")
            pipe.to("cuda")
        else:
            stage(f"Enabling CPU offload (VRAM≈{vram_gb:.1f}GB)")
            pipe.enable_model_cpu_offload()

        self.pipe = pipe
        stage(f"FLUX ready in {time.perf_counter() - t0:.1f}s")
        stage("Models ready")

    def process(
        self,
        image: Image.Image,
        *,
        prompt: str = DEFAULT_PROMPT,
        max_side: int = DEFAULT_MAX_SIDE,
        steps: int = DEFAULT_STEPS,
        guidance: float = DEFAULT_GUIDANCE,
        seed: int = DEFAULT_SEED,
        on_stage: StageFn = None,
    ) -> dict:
        def stage(msg: str) -> None:
            print(msg, flush=True)
            if on_stage:
                on_stage(msg)

        self.load(on_stage=on_stage)
        assert self.pipe is not None

        stage("Preparing input")
        ref = resize_multiple(image.convert("RGB"), max_side=max_side)

        stage(f"FLUX inference {ref.size[0]}x{ref.size[1]} steps={steps}")
        t0 = time.perf_counter()
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        out_img = self.pipe(
            prompt=prompt,
            image=ref,
            height=ref.size[1],
            width=ref.size[0],
            guidance_scale=float(guidance),
            num_inference_steps=int(steps),
            generator=gen,
        ).images[0]
        stage(f"FLUX done ({time.perf_counter() - t0:.1f}s)")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        stage("Image complete")
        return {"image": out_img}
