"""CPU checks for the mesh helpers that the TPU trainer depends on."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from hamic_jax.sharding import (
    DeviceLayout,
    device_label,
    fit_micro_batch,
    peak_memory_gib,
)


def test_layout_picks_a_divisor_and_rejects_zero() -> None:
    with pytest.raises(ValueError):
        DeviceLayout.for_batch(0)
    layout = DeviceLayout.for_batch(6)
    assert 6 % layout.data_parallel == 0
    assert layout.mesh.devices.size == layout.data_parallel


def test_eval_sharding_keeps_each_sequence_whole() -> None:
    layout = DeviceLayout.for_batch(6)
    batch = layout.place_batch(np.zeros((6, 5), np.int32))
    assert batch.sharding.spec == P("data", None)
    for shard in batch.addressable_shards:
        assert shard.data.shape == (6 // layout.data_parallel, 5)


def test_stack_sharding_keeps_the_accumulation_axis_replicated() -> None:
    """Sharding the accumulation axis would give each chip a different micro-step."""
    layout = DeviceLayout.for_batch(6)
    assert layout.stack_sharding.spec == P(None, "data", None)
    stacked = layout.place_stack(np.zeros((2, 6, 4), np.int32))
    assert stacked.shape == (2, 6, 4)
    assert stacked.sharding.spec == P(None, "data", None)


def test_replicated_spec_marks_non_array_leaves_static() -> None:
    layout = DeviceLayout.for_batch(6)
    tree = {"weight": jnp.ones((2, 2), jnp.float32), "empty": (), "none": None}
    spec = layout.replicated_spec(tree)
    assert spec["weight"] == P()
    assert spec["empty"] == ()
    assert spec["none"] is None


def test_device_label_and_memory_are_reported() -> None:
    label = device_label()
    assert label and "-" in label
    memory = peak_memory_gib()
    assert memory is None or memory >= 0.0


def _chips(kind: str, count: int) -> list[Any]:
    return [SimpleNamespace(device_kind=kind) for _ in range(count)]


def test_fit_micro_batch_keeps_v5e8_per_chip_rows_on_a_smaller_slice() -> None:
    """A 16 GiB chip must not receive eight times the reference rows."""
    one = _chips("TPU v5 lite", 1)
    assert fit_micro_batch(192, 4, 512, one) == (24, 32)
    assert fit_micro_batch(96, 8, 512, one) == (12, 64)
    four = _chips("TPU v5 lite", 4)
    assert fit_micro_batch(192, 4, 512, four) == (96, 8)


def test_fit_micro_batch_leaves_the_reference_slice_and_other_chips_alone() -> None:
    eight = _chips("TPU v5 lite", 8)
    assert fit_micro_batch(192, 4, 512, eight) == (192, 4)
    assert fit_micro_batch(96, 8, 512, eight) == (96, 8)
    v5p = _chips("TPU v5p", 1)
    assert fit_micro_batch(192, 4, 512, v5p) == (192, 4)


def test_fit_micro_batch_rejects_a_changed_token_count() -> None:
    three = _chips("TPU v5 lite", 3)
    with pytest.raises(ValueError, match="run id"):
        fit_micro_batch(192, 1, 512, three)
