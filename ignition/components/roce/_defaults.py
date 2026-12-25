# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared RoCEnante serving-wait defaults and validation."""

import operator

# Polls of a peer flag before the kernel gives up (each poll is a system-scope
# load of host memory, roughly a microsecond): about 20 s.
DEFAULT_SPIN_LIMIT = 20_000_000
MAX_SPIN_LIMIT = 0xFFFFFFFF


def validate_spin_limit(spin_limit: int) -> int:
    """Validate the Uint32 peer-flag poll bound passed to RoCEnante kernels."""
    if isinstance(spin_limit, bool):
        raise TypeError(f"spin_limit must be an integer, got {spin_limit!r}")
    try:
        value = operator.index(spin_limit)
    except TypeError as error:
        raise TypeError(f"spin_limit must be an integer, got {spin_limit!r}") from error
    if not 1 <= value <= MAX_SPIN_LIMIT:
        raise ValueError(f"spin_limit must be in 1..{MAX_SPIN_LIMIT}, got {spin_limit}")
    return value
