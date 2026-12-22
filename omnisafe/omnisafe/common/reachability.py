"""Reachability targets for the RCRL and RESPO baselines."""

import torch


def signed_violation(cost: torch.Tensor) -> torch.Tensor:
    """Encode the benchmark's binary step feedback as h <= 0 safe, h > 0 unsafe."""
    return (cost > 0).to(cost.dtype) * 2.0 - 1.0


def reachability_q_target(
    h: torch.Tensor,
    done: torch.Tensor,
    next_q: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Discounted reachability backup. At a true terminal the target is exactly h."""
    # gamma interpolates between the current signed violation and the worse of the
    # current and successor values. At gamma=1 a future violation propagates by a max.
    continuation = (1.0 - gamma) * h + gamma * torch.maximum(h, next_q)
    return torch.where(done.bool(), h, continuation)


def maximum_to_go(h: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """Suffix maximum on one path, including a scalar endpoint value."""
    # For [h_0, ..., h_last, tail], entry t needs max(h_t, ..., h_last, tail).
    # A cumulative maximum in reverse order computes every entry in one pass.
    sequence = torch.cat((h, tail.reshape(1)))
    return sequence.flip((0,)).cummax(0).values.flip((0,))[:-1]


def violation_to_go(cost: torch.Tensor, tail: torch.Tensor, discount: float) -> torch.Tensor:
    """Return max(1[c_t>0], discount*y_{t+1}) up to this path's endpoint."""
    time = torch.arange(cost.numel(), device=cost.device)
    end = cost.numel()
    # The reverse cumulative minimum finds the first hit j at or after each t.
    # A hit contributes discount**(j-t), including 1 at the hit itself. With a
    # discount below one, earlier hits therefore receive more weight than later hits.
    next_hit = torch.where(cost > 0, time, end).flip((0,)).cummin(0).values.flip((0,))
    # The sentinel j=end means the whole observed suffix was safe. Its target is
    # discount**(end-t) times the continuation supplied by the caller.
    return discount ** (next_hit - time) * torch.where(next_hit < end, 1.0, tail)
