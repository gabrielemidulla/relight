from __future__ import annotations

from typing import Literal

ShadowPreset = Literal["simple", "detailed"]

SHADOW_PRESETS: tuple[str, ...] = ("simple", "detailed")
DEFAULT_SHADOWS: ShadowPreset = "simple"

_BASE = (
    "Commercial ecommerce product photograph on pure white seamless paper cyclorama, "
    "empty white background only, identical crop and framing as the reference image. "
    "Keep the exact same furniture identity, shape, materials, colors and framing from the reference — "
    "same objects only, nothing else in the frame. "
    "Lighting: large overhead softbox slightly camera-left, light itself not visible in frame. "
    "Background is blank seamless white paper filling the entire frame edge to edge, "
    "empty studio void with only the furniture and its floor contact shadows visible."
)

_SHADOWS: dict[str, str] = {
    "simple": (
        "Grounding: soft neutral gray contact shadows only where the object touches the floor — "
        "simple low-contrast blobs under each contact point, minimal ambient falloff. "
        "Shadows are neutral gray, natural photographic occlusion."
    ),
    "detailed": (
        "Grounding: subtle physically accurate contact shadows only where the feet touch the floor — "
        "dark and slightly sharper at each contact point, then a very light soft gray ambient falloff under the base. "
        "Shadows are neutral gray, low contrast, natural photographic occlusion."
    ),
}


def build_prompt(shadows: str = DEFAULT_SHADOWS) -> str:
    shadows_key = str(shadows).strip().lower()
    if shadows_key not in _SHADOWS:
        raise ValueError(
            f"Invalid shadows preset {shadows!r}; expected one of {list(SHADOW_PRESETS)}"
        )
    return " ".join((_BASE, _SHADOWS[shadows_key]))
