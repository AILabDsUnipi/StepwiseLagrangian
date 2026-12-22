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
"""Shared stepwise dual update and policy advantages for PPO and TRPO."""

from __future__ import annotations

import math

import torch

from omnisafe.common.lagrange import LagrangeNetwork
from omnisafe.common.rdc import NN_LOSSES, SURROGATE_LOSSES, remaining_discounted_cost, validate_losses
from omnisafe.utils import distributed


class StepwiseLagrangian:
    """Use a learned multiplier while leaving the policy optimizer to PPO or TRPO."""

    def _init(self) -> None:
        super()._init()
        cfg = self._cfgs.lagrange_cfgs
        self.cost_gamma = self._cfgs.algo_cfgs.cost_gamma
        if not self._cfgs.algo_cfgs.use_cost:
            raise ValueError('Stepwise Lagrangian methods require a cost critic.')
        validate_losses(cfg.nn_loss, cfg.surrogate_loss, self.cost_gamma)
        self._target_mode = NN_LOSSES[cfg.nn_loss]
        self._policy_mode = SURROGATE_LOSSES[cfg.surrogate_loss]
        if self._target_mode is not None:
            self._buf.configure_rdc(cfg.cost_limit, self._target_mode)

        self._lagrange = LagrangeNetwork(
            obs_space=self._env.observation_space,
            act_space=self._env.action_space,
            model_cfgs=self._cfgs.model_cfgs,
            w_actions=cfg.w_actions,
        ).to(self._device)
        if distributed.world_size() > 1:
            distributed.sync_params(self._lagrange)
        self._lambda_optimizer = getattr(torch.optim, cfg.lambda_optimizer)(
            self._lagrange.parameters(), lr=cfg.lambda_lr,
        )
        # Include the multiplier in the initial checkpoint as well as later saves.
        self._extra_checkpoint = {'lagrange': self._lagrange}

    def _init_log(self) -> None:
        super()._init_log()
        for suffix in ('', 'Min', 'Max', 'Loss'):
            self._logger.register_key('Metrics/LagrangeMultiplier' + suffix)
        if self._target_mode:
            self._logger.register_key('Value/AdvCostTarget')
        if self._target_mode or self._policy_mode:
            self._logger.register_key('Value/RDC')
        if self._policy_mode:
            self._logger.register_key('Value/WeightedRoom')
            self._logger.register_key('Metrics/NextLagrangeMultiplier')
            if self._cfgs.lagrange_cfgs.surrogate_loss.endswith('_normalized'):
                self._logger.register_key('Value/AdvCostWeightedRoomNorm')

    def _update(self, epoch: int) -> None:
        """Fit the multiplier and update the policy on the same rollout."""
        cfg = self._cfgs.lagrange_cfgs
        data = self._buf.get()
        if self._target_mode is None:
            mean_cost = self._logger.get_stats('Metrics/EpCost')[0]
            if not math.isfinite(mean_cost):
                raise ValueError('The default multiplier loss needs a completed episode.')
            residual = torch.full_like(data['adv_c'], mean_cost - cfg.cost_limit)
        else:
            residual = data['adv_c'] - data['adv_c_target']
            self._logger.store({'Value/AdvCostTarget': data['adv_c_target'].mean().item()})
            if not self._policy_mode:
                self._logger.store({'Value/RDC': data['rdc'].mean().item()})

        self._lagrange.update_lagrange_multiplier(
            data['obs'], data['act'], residual, self._lambda_optimizer,
            cfg.lambda_batch_size, cfg.lambda_update_iters, self._logger,
        )
        # The dual and critic are fixed during the policy update. Compute this once
        # before PPO shuffles minibatches or TRPO starts its line search.
        data['actor_adv'] = self._stepwise_advantage(data)
        super()._update(epoch, data=data)

    @torch.no_grad()
    def _stepwise_advantage(self, data: dict[str, torch.Tensor]) -> torch.Tensor:
        """Combine reward and cost advantages with the requested room correction."""
        cfg = self._cfgs.lagrange_cfgs
        penalty = self._lagrange(data['obs'], data['act']).squeeze(-1)
        adv_r, adv_c = data['adv_r'], data['adv_c']
        if self._policy_mode is None:
            return (adv_r - penalty * adv_c) / (1 + penalty)

        # The actor can use a different estimate of previous spending from the dual.
        if self._policy_mode == self._target_mode:
            rdc = data['rdc']
        else:
            rdc = remaining_discounted_cost(
                cfg.cost_limit, self.cost_gamma, data['timestep'], data['total_cost'],
                self._policy_mode,
            )
        next_obs = data['next_obs']
        next_act = self._actor_critic.actor.predict(next_obs, deterministic=False)
        next_value = self._actor_critic.cost_critic(next_obs)[0].reshape(-1)
        next_penalty = self._lagrange(next_obs, next_act).squeeze(-1)
        weighted_room = penalty * rdc - self.cost_gamma * next_penalty * next_value
        self._logger.store({
            'Value/RDC': rdc.mean().item(),
            'Value/WeightedRoom': weighted_room.mean().item(),
            'Metrics/NextLagrangeMultiplier': next_penalty.mean().item(),
        })
        if not cfg.surrogate_loss.endswith('_normalized'):
            return (adv_r - penalty * adv_c + weighted_room) / (1 + penalty)

        # Preserve the original normalized surrogate: center the unweighted
        # cost residual across the entire rollout before applying lambda(s, a).
        adjusted = adv_c - (rdc - self.cost_gamma * next_value)
        centered = adjusted - distributed.dist_statistics_scalar(adjusted)[0]
        self._logger.store({'Value/AdvCostWeightedRoomNorm': centered.mean().item()})
        advantage = (adv_r - penalty * centered) / (1 + penalty)
        if cfg.surrogate_loss.endswith('_corrected_normalized'):
            advantage = advantage / (1 - self.cost_gamma)
        return advantage
