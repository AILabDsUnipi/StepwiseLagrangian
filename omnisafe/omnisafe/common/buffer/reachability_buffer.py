"""On-policy rollout buffers for reachability methods."""

from __future__ import annotations

from omnisafe.common.buffer.vector_onpolicy_buffer import VectorOnPolicyBuffer


class ReachabilityBuffer(VectorOnPolicyBuffer):
    """Keep each trajectory boundary alongside the ordinary reward and cost GAE."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.paths: list[tuple[slice, bool, bool]] = []

    def finish_path(
        self,
        last_value_r=None,
        last_value_c=None,
        idx=0,
        *,
        terminated=False,
        truncated=False,
    ):
        buffer = self.buffers[idx]
        offset = idx * buffer.max_size  # get() concatenates the environment buffers
        segment = slice(offset + buffer.path_start_idx, offset + buffer.ptr)
        # Compute returns inside this slice so targets cannot cross a reset or enter
        # another environment's trajectory. A time limit sets only the completion
        # flag when the MDP is still nonterminal. A mid-episode rollout cut sets neither.
        self.paths.append((segment, terminated, terminated or truncated))
        super().finish_path(last_value_r, last_value_c, idx)


class EpisodeBudgetBuffer(ReachabilityBuffer):
    """Stop returns at the study horizon. Bootstrap only a cut inside an episode."""

    def finish_path(
        self, last_value_r=None, last_value_c=None, idx=0, *, terminated=False, truncated=False
    ):
        # The RESPO-soft budget covers exactly one episode, including its time limit.
        # None gives the base buffer a zero tail for reward and soft cost at that boundary.
        # At a mid-episode cut the adapter's critic predictions pass through as the tails.
        if terminated or truncated:
            last_value_r = last_value_c = None
        super().finish_path(
            last_value_r, last_value_c, idx, terminated=terminated, truncated=truncated
        )
