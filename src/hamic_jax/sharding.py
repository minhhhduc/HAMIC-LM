"""Device layout for one TPU host running data-parallel training.

Every optimizer step shards the packed batch over the local chips. Parameters and
optimizer state are replicated: a v5e-8 has 16 GiB per chip, which holds the full
fp32 state of every public pretraining preset up to ``hamic-d500m``. The batch is
split only along the ``data`` mesh axis. The all-reduce combines gradients weighted by
valid-token counts to recover the full micro-batch objective.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

__all__ = [
    "DeviceLayout",
    "V5E_REFERENCE_CHIPS",
    "device_label",
    "fit_micro_batch",
    "peak_memory_gib",
]

# The config's ``micro_batch_size`` is global across the data mesh and is authored for
# the documented v5e-8 baseline (docs/architecture/tpu-jax/04-tpu-runtime.md §4): a
# v5e-8 sees ``micro_batch_size / 8`` rows per chip. Every v5e chip has the same 16 GiB
# of HBM whatever the slice size, so a smaller slice must keep that per-chip geometry.
V5E_REFERENCE_CHIPS = 8


def _parallel(batch_size: int, chips: int) -> int:
    """Largest divisor of ``batch_size`` among ``chips``, as :meth:`DeviceLayout.for_batch`."""
    return next((size for size in range(chips, 0, -1) if batch_size % size == 0), 1)


def _tpu_name(kind: str) -> str | None:
    """Short generation name for a TPU ``device_kind`` (``v5e``, ``v5p``, ``v6e``)."""
    lowered = kind.lower()
    if "v5 lite" in lowered:
        return "v5e"
    if "v6 lite" in lowered:
        return "v6e"
    match = re.search(r"v\d+[a-z]?", lowered)
    return match.group(0) if match is not None else None


def fit_micro_batch(
    micro_batch_size: int,
    grad_accum_steps: int,
    seq_len: int,
    devices: Sequence[Any] | None = None,
) -> tuple[int, int]:
    """Scale an eight-chip v5e micro-batch down to this slice, keeping tokens per step.

    A slice with fewer than eight v5e chips leaves each chip with
    ``micro_batch_size / chips`` rows, which overflows the 16 GiB of a single chip. This
    keeps the per-chip micro-batch of the reference slice and raises the accumulation
    count so the optimizer step consumes the same number of tokens.

    Returns:
        The fitted ``(micro_batch_size, grad_accum_steps)``. Unchanged on non-v5e devices
        and whenever the current per-chip micro-batch already fits the reference.

    Raises:
        ValueError: If the step's token count cannot be preserved exactly; the geometry
            would then define a different run. Use a run id for that new identity.
    """
    available = tuple(jax.local_devices() if devices is None else devices)
    if not available:
        raise RuntimeError("no JAX devices are visible")
    if micro_batch_size < 1 or grad_accum_steps < 1 or seq_len < 1:
        raise ValueError("batch geometry must be positive")
    if _tpu_name(str(available[0].device_kind)) != "v5e":
        return micro_batch_size, grad_accum_steps
    chips = len(available)
    reference = micro_batch_size // _parallel(micro_batch_size, V5E_REFERENCE_CHIPS)
    if micro_batch_size // _parallel(micro_batch_size, chips) <= reference:
        return micro_batch_size, grad_accum_steps
    fitted = reference * chips
    tokens_per_step = seq_len * micro_batch_size * grad_accum_steps
    if tokens_per_step % (seq_len * fitted):
        raise ValueError(
            f"cannot keep {tokens_per_step} tokens per step with micro_batch_size "
            f"{fitted} on {chips} v5e chip(s); give this geometry its own run id"
        )
    return fitted, tokens_per_step // (seq_len * fitted)


@dataclass(frozen=True)
class DeviceLayout:
    """A one-dimensional data-parallel mesh and its named shardings."""

    mesh: Mesh
    data_parallel: int

    @classmethod
    def for_batch(
        cls,
        batch_size: int,
        devices: Sequence[Any] | None = None,
    ) -> DeviceLayout:
        """Use the largest divisor of ``batch_size`` among the available chips.

        A batch that is smaller than the chip count (a drill, or an evaluation batch)
        keeps every chip busy only when it divides evenly. Uneven sharding would pad
        the batch and change the loss, so the remainder stays idle instead.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        available = tuple(jax.local_devices() if devices is None else devices)
        if not available:
            raise RuntimeError("no JAX devices are visible")
        count = _parallel(batch_size, len(available))
        array = np.asarray(available[:count], dtype=object)
        return cls(mesh=Mesh(array, ("data",)), data_parallel=count)

    @property
    def param_sharding(self) -> NamedSharding:
        """Replicated sharding for parameters and optimizer state."""
        return NamedSharding(self.mesh, P())

    @property
    def batch_sharding(self) -> NamedSharding:
        """Sharding for ``[batch, seq]`` inputs: split the batch over the mesh."""
        return NamedSharding(self.mesh, P("data", None))

    @property
    def stack_sharding(self) -> NamedSharding:
        """Sharding for ``[accum, batch, seq]`` stacks: split only the batch axis."""
        return NamedSharding(self.mesh, P(None, "data", None))

    def replicate(self, tree: Any) -> Any:
        """Place every array leaf on all chips with the replicated sharding."""
        return jax.tree.map(
            lambda leaf: jax.device_put(leaf, self.param_sharding),
            tree,
        )

    def replicated_spec(self, tree: Any) -> Any:
        """Replicated ``PartitionSpec`` for array leaves; ``None`` for static leaves.

        ``shard_map`` treats a ``None`` spec as a static argument. Optax state normally
        holds only arrays, but a transform may add a static leaf; mapping that leaf to
        ``PartitionSpec()`` would make ``shard_map`` try to shard it and fail.
        """
        return jax.tree.map(
            lambda leaf: P() if isinstance(leaf, (jax.Array, np.ndarray)) else None,
            tree,
        )

    def place_batch(self, rows: Any) -> jax.Array:
        """Place one host batch on the mesh, sharded along its first axis."""
        array = rows if isinstance(rows, jax.Array) else np.asarray(rows, dtype=np.int32)
        return jax.device_put(array, self.batch_sharding)

    def place_stack(self, rows: Any) -> jax.Array:
        """Place ``[accum, batch, seq]`` training input, splitting the batch axis."""
        array = rows if isinstance(rows, jax.Array) else np.asarray(rows, dtype=np.int32)
        return jax.device_put(array, self.stack_sharding)


def device_label() -> str:
    """Short device name for metric records, such as ``v5e-8`` or ``cpu-1``."""
    devices = jax.local_devices()
    backend = jax.default_backend()
    kind = str(devices[0].device_kind) if devices else backend
    if backend == "tpu":
        name = _tpu_name(kind) or "tpu"
        return f"{name}-{len(devices)}"
    return f"{backend}-{len(devices)}"


def peak_memory_gib() -> float | None:
    """Peak device memory in GiB when the backend exposes memory statistics."""
    try:
        stats = jax.local_devices()[0].memory_stats()
    except (RuntimeError, ValueError, NotImplementedError):
        return None
    if not stats:
        return None
    peak = stats.get("peak_bytes_in_use", stats.get("bytes_in_use"))
    return round(float(peak) / 2**30, 2) if peak else None