# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compiled warmup across hosts waits longer for a peer than the graphs capture does."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from ignition.preparation import capture
from ignition.preparation.collectives import WARMUP_SPIN_LIMIT, warmup_wait


@pytest.mark.parametrize("serving", [80_000_000, 750_000_000])
def test_compiled_warmup_widens_the_roce_wait_and_capture_keeps_the_serving_wait(monkeypatch, serving):
    waits = []
    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    runtime = SimpleNamespace(spin_limit=serving)

    @contextmanager
    def capture_scope(*, stream):
        waits.append(("capture", runtime.spin_limit))
        yield

    runtime.capture = capture_scope
    forward = lambda: None
    forward.prepare_capture = lambda: 0
    forward.capture_allocation_sizes = ()
    forward.retire_after_capture = lambda: None

    class Cache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, functions, signatures, **kwargs):
            waits.append(("warm", runtime.spin_limit))
            return functions

    coordinator = SimpleNamespace(spans_hosts=True, ranks=(0, 1), group=None, barrier=lambda name, ranks: None)
    monkeypatch.setattr(capture, "ForwardCache", Cache)
    monkeypatch.setattr(capture.torch.distributed, "all_gather_object", lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out)))
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)

    monkeypatch.setattr(capture.torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(capture.torch.cuda, "graph", lambda *args, **kwargs: nullcontext())
    graphs, _ = capture.capture_forwards({"decode": forward}, {"decode": SimpleNamespace(kind="decode")},
        session=SimpleNamespace(namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext),
        device="cuda:0", stream=stream, pool=None, collective=runtime, coordinator=coordinator)
    assert graphs == {"decode": "graph"}
    assert waits == [("warm", max(serving, WARMUP_SPIN_LIMIT)), ("capture", serving)]
    assert runtime.spin_limit == serving


def test_warmup_wait_restores_the_configured_serving_spin_limit():
    configured = 80_000_000
    runtime = SimpleNamespace(spin_limit=configured)
    remote = SimpleNamespace(spans_hosts=True)
    with warmup_wait(runtime, remote):
        assert runtime.spin_limit == WARMUP_SPIN_LIMIT
    assert runtime.spin_limit == configured

    above = WARMUP_SPIN_LIMIT + 1_000_000
    runtime.spin_limit = above
    with warmup_wait(runtime, remote):
        assert runtime.spin_limit == above
    assert runtime.spin_limit == above

    local = SimpleNamespace(spans_hosts=False)
    runtime.spin_limit = configured
    with warmup_wait(runtime, local):
        assert runtime.spin_limit == configured
    assert runtime.spin_limit == configured
