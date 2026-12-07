"""Low-cost image comparison metrics for character-reference evaluation.

These metrics describe visual resemblance only. They are not face recognition,
identity verification, or a guarantee that two frames show the same person.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

from PIL import Image, ImageOps


@dataclass(frozen=True)
class ImageComparison:
    reference: str
    candidate: str
    normalized_pixel_error: float
    dhash_distance: int
    color_histogram_intersection: float
    interpretation: str = "visual similarity proxies only; not identity verification"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _load_rgb(path: str | Path, size: int = 64) -> Image.Image:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    with Image.open(p) as source:
        return ImageOps.fit(source.convert("RGB"), (size, size), method=Image.Resampling.BILINEAR)


def _dhash(image: Image.Image) -> int:
    gray = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = list(gray.getdata())
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return value


def _histogram_intersection(a: Image.Image, b: Image.Image, bins: int = 16) -> float:
    total = 0.0
    for channel in range(3):
        ha = [0] * bins
        hb = [0] * bins
        for value in a.getchannel(channel).getdata():
            ha[min(bins - 1, value * bins // 256)] += 1
        for value in b.getchannel(channel).getdata():
            hb[min(bins - 1, value * bins // 256)] += 1
        count = a.width * a.height
        total += sum(min(x / count, y / count) for x, y in zip(ha, hb))
    return total / 3.0


def compare_images(reference: str | Path, candidate: str | Path) -> ImageComparison:
    """Compare two images using simple, interpretable visual metrics.

    Pixel error is sensitive to pose/crop/lighting. dHash is coarse structure;
    histogram intersection compares broad color distribution. None measures identity.
    """
    ref = _load_rgb(reference)
    cand = _load_rgb(candidate)
    rp = list(ref.getdata())
    cp = list(cand.getdata())
    error = sum(abs(x - y) for px, py in zip(rp, cp) for x, y in zip(px, py))
    normalized_error = error / (len(rp) * 3 * 255)
    distance = (_dhash(ref) ^ _dhash(cand)).bit_count()
    return ImageComparison(
        reference=str(reference),
        candidate=str(candidate),
        normalized_pixel_error=round(normalized_error, 6),
        dhash_distance=distance,
        color_histogram_intersection=round(_histogram_intersection(ref, cand), 6),
    )
