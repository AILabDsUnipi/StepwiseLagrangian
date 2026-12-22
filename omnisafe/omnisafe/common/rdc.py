# Copyright 2023 OmniSafe Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Remaining discounted cost (RDC) and supported stepwise objectives."""

from __future__ import annotations

import torch

_PREFIX = 'cost_advantage_with_advantage_based_target_w_inf_horizon_rdc_'
NN_LOSSES = {
    'default': None,
    _PREFIX + 'expected': 'expected',
    _PREFIX + 'pessimistic': 'pessimistic',
    _PREFIX + 'optimistic': 'optimistic',
}
SURROGATE_LOSSES = {
    'default': None,
    _PREFIX + 'expected_normalized': 'expected',
    _PREFIX + 'expected_corrected_normalized': 'expected',
    _PREFIX + 'pessimistic': 'pessimistic',
    _PREFIX + 'pessimistic_normalized': 'pessimistic',
    _PREFIX + 'pessimistic_corrected_normalized': 'pessimistic',
    _PREFIX + 'optimistic': 'optimistic',
    _PREFIX + 'optimistic_normalized': 'optimistic',
    _PREFIX + 'optimistic_corrected_normalized': 'optimistic',
}


def validate_losses(nn_loss: str, surrogate_loss: str, cost_gamma: float) -> None:
    """Reject unsupported choices before collecting any trajectories."""
    if nn_loss not in NN_LOSSES:
        raise ValueError(f'Unsupported nn_loss {nn_loss!r}. Choose from {tuple(NN_LOSSES)}.')
    if surrogate_loss not in SURROGATE_LOSSES:
        raise ValueError(
            f'Unsupported surrogate_loss {surrogate_loss!r}. Choose from {tuple(SURROGATE_LOSSES)}.'
        )
    if not 0 <= cost_gamma <= 1:
        raise ValueError('cost_gamma must be in [0, 1].')
    if cost_gamma == 1 and surrogate_loss.endswith('_corrected_normalized'):
        raise ValueError('The corrected surrogate requires cost_gamma < 1.')


def remaining_discounted_cost(
    budget: float,
    gamma: float,
    timestep: torch.Tensor,
    spent: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Estimate the remaining budget immediately before each action.

    Only the undiscounted sum of past costs is known. The pessimistic estimate
    puts it at the first step, the optimistic one at the last, and the expected
    one spreads it evenly across the previous steps.
    """
    if mode == 'pessimistic':
        discounted = spent
    elif mode == 'optimistic':
        discounted = gamma ** (timestep - 1).clamp_min(0) * spent
    elif mode == 'expected':
        if gamma == 1:
            discounted = spent
        else:
            discount_sum = (1 - gamma**timestep) / (1 - gamma)
            discounted = discount_sum * (spent / timestep.clamp_min(1))
    else:
        raise ValueError(f'Unknown RDC mode {mode!r}.')
    return budget - discounted
