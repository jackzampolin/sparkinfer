"""Public surface for :mod:`sparkinfer.moe.trellis_moe`."""

from __future__ import annotations

from ..._lib.gating import default_is_supported
from . import META
from ._impl import (
    TrellisMoEBinding as Binding,
)
from ._impl import (
    TrellisMoECaps as Caps,
)
from ._impl import (
    TrellisMoEPlan as Plan,
)
from ._impl import (
    TrellisMoEWeights as Weights,
)
from ._impl import (
    bind_trellis_moe as bind,
)
from ._impl import (
    clear_trellis_moe_caches as clear_caches,
)
from ._impl import (
    plan_trellis_moe as plan,
)
from ._impl import (
    prepare_trellis_moe_weights as prepare_weights,
)
from ._impl import (
    run_trellis_moe as run,
)
from ._lora_impl import (
    TrellisLoRABinding as LoRABinding,
)
from ._lora_impl import (
    TrellisLoRAPlan as LoRAPlan,
)
from ._lora_impl import (
    bind_trellis_lora as bind_lora,
)
from ._lora_impl import (
    plan_trellis_lora as plan_lora,
)


def is_supported(device=None) -> bool:
    """Return whether ``device`` supports the SM12x Trellis kernel stack."""
    return default_is_supported(device, requires=META.requires)


__all__ = [
    "Binding",
    "Caps",
    "LoRABinding",
    "LoRAPlan",
    "Plan",
    "Weights",
    "bind",
    "bind_lora",
    "clear_caches",
    "is_supported",
    "plan",
    "plan_lora",
    "prepare_weights",
    "run",
]
