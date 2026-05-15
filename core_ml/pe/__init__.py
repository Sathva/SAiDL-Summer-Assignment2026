"""PE registry."""
from core_ml.pe.base import PEBase
from core_ml.pe.sinusoidal import SinusoidalPE
from core_ml.pe.rope import RotaryPositionalEmbedding
from core_ml.pe.alibi import ALiBi
from core_ml.pe.relative import RelativePE


REGISTRY = {
    "sinusoidal": SinusoidalPE,
    "rope": RotaryPositionalEmbedding,
    "alibi": ALiBi,
    "relative": RelativePE,
}


def build_pe(name: str, **kwargs) -> PEBase:
    if name not in REGISTRY:
        raise KeyError(f"Unknown PE '{name}'. Known: {list(REGISTRY)}")
    return REGISTRY[name](**kwargs)


__all__ = ["PEBase", "REGISTRY", "build_pe"]
