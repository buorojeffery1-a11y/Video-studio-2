\"\"\"BUORON: an original, experimental mobile-first image-to-video research project.\"\"\"

__all__ = [\"BuoronTinyMotion\", \"BuorinTinyMotionCompletion\"]

def __getattr__(name):
    # Keep pure-Python planning utilities importable without installing PyTorch.
    if name in {\"BuoronTinyMotion\", \"BuorinTinyMotionCompletion\"}:
        from . import model
        return getattr(model, name)
    raise AttributeError(f\"module {__name__!r} has no attribute {name!r}\")
