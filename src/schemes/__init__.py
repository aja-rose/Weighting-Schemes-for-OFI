from __future__ import annotations

from .base import WeightingScheme, SCHEME_REGISTRY
from .tier0 import EqualWeight, PCAIntegrated
from .tier1 import PowerLawDecay, ExponentialDecay, VolumeProportional, QueueProportional
from .tier_d import PLSWeighting
from .tier_k import ElasticNetWeighting, RidgeWeighting, LASSOWeighting


def get_all_schemes() -> list[WeightingScheme]:
    """Return instances of all implemented schemes."""
    return [
        EqualWeight(),
        PCAIntegrated(),
        PowerLawDecay(),
        ExponentialDecay(),
        VolumeProportional(),
        QueueProportional(),
        PLSWeighting(),
        ElasticNetWeighting(),
        RidgeWeighting(),
        LASSOWeighting(),
    ]


def get_schemes_by_tier(tier: int) -> list[WeightingScheme]:
    """Filter schemes by DoF tier."""
    return [s for s in get_all_schemes() if s.tier == tier]
