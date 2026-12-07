"""BUORON: an original, experimental mobile-first image-to-video research project."""

__all__ = ["BuoronTinyMotion"]

def __getattr__(name):
    # Keep pure-Python planning utilities importable without installing PyTorch.
    if name == "BuoronTinyMotion":
        from .model import BuoronTinyMotion
        return BuoronTinyMotion
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
