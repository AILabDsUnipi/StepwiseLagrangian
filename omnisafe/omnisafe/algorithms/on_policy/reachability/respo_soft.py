"""RESPO with a soft cost budget and discounted reachability of a budget breach.

This is the study's adaptation of Ganai et al., Appendix D.8, Eq. (10).
https://proceedings.neurips.cc/paper_files/paper/2023/file/dca63f2650fe9e88956c1b68440b8ee9-Paper-Conference.pdf#page=31
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from omnisafe.algorithms import registry
from omnisafe.algorithms.on_policy.reachability.respo import RESPO
from omnisafe.common.buffer.reachability_buffer import EpisodeBudgetBuffer
from omnisafe.common.reachability import violation_to_go
from omnisafe.utils import distributed
from omnisafe.utils.math import discount_cumsum


@registry.register
class RESPOSoft(RESPO):
    """One soft and one hard term from Eq. (10), both using the fixed episode budget.

    At the initial observation the objective is
    (1-p) * (-V_r + lambda_sc * (V_sc-B) + lambda_h * V_h) + p * V_h.
    PPO weights each transition using the prediction at its current observation.
    """

    registry_name = 'RESPO-soft'
    buffer_type = EpisodeBudgetBuffer
    multiplier_metric = 'Metrics/HardLagrangeMultiplier'

    def _check_reachability_config(self):
        budget = self.cost_limit
        if type(budget) not in (int, float) or not math.isfinite(budget) or budget < 0:
            raise ValueError('RESPO-soft requires a finite nonnegative lagrange_cfgs.cost_limit')

    def _init(self):
        super()._init()
        self._env.continue_episodes = True
        # Carry the initial risk and discounted soft cost across rollout cuts for each environment.
        self._unfinished_episodes: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # The inherited cost critic V_sc learns discounted raw step costs. This second
        # critic V_h learns discounted excess incurred above the budget. Both predict
        # amounts of cost. The inherited REF p(o_t) predicts discounted reachability.
        self.overrun_critic = self._new_head('softplus')
        lr = self._cfgs.model_cfgs.critic.lr
        self.overrun_optimizer = torch.optim.Adam(self.overrun_critic.parameters(), lr=lr)
        self._scheduled_rates.append((self.overrun_optimizer, lr))
        # Start the two scalar multipliers at the same value and train them independently.
        # raw_penalty belongs to the hard constraint inherited from RESPO.
        self.raw_soft_penalty = nn.Parameter(self.raw_penalty.detach().clone())
        self.penalty_optimizer.add_param_group({'params': [self.raw_soft_penalty]})
        self._extra_checkpoint.update(
            overrun_critic=self.overrun_critic,
            raw_soft_penalty=self.raw_soft_penalty,
        )

    def _init_log(self):
        super()._init_log()
        self._logger.register_key('Metrics/SoftLagrangeMultiplier')
        self._logger.register_key('Loss/OverrunCritic')

    @torch.no_grad()
    def _budget_targets(self, data, paths):
        cfg = self._cfgs.algo_cfgs
        budget = self.cost_limit
        gamma = cfg.gamma
        risk = self.ref(data['obs']).squeeze(-1)
        overrun = self.overrun_critic(data['obs']).squeeze(-1)
        # C_t is raw accumulated cost before action t. The rollout tracks C_t and time
        # even when the observation omits them. B stays fixed for the entire episode.
        # Reaching exactly B is allowed. With nonnegative costs, the new excess is
        # h_t = [C_t+c_t-B]_+ - [C_t-B]_+. At B=25 a move from 24 to 27 incurs
        # h_t=2. Staying at 27 incurs h_t=0 while the breach indicator stays true.
        cost = data['cost']
        raw_before = data['total_cost']
        over_budget = raw_before + cost > budget
        remaining = (budget - raw_before).clamp_min(0)
        hard_cost = (cost - remaining).clamp_min(0)
        # The soft dual needs G_sc(0). Using the episode timestep as the exponent
        # preserves the original discount on later segments of the same episode.
        discounted_soft_cost = cost * (gamma ** data['timestep'])
        ref_target = torch.empty_like(risk)
        hard_target = torch.empty_like(overrun)
        hard_adv = torch.empty_like(overrun)
        soft_sum = risk.new_zeros(())
        completed_episodes = 0

        for segment, _, complete in paths:
            start, end = segment.start, segment.stop - 1
            env_index = start // self._steps_per_epoch
            # Recover the original p(o_0) and partial G_sc(0) if this environment
            # continued across an epoch. Each finished episode contributes one soft residual.
            initial_risk = risk[start]
            soft_return = discounted_soft_cost[segment].sum()
            if env_index in self._unfinished_episodes:
                initial_risk, previous_soft_return = self._unfinished_episodes.pop(env_index)
                soft_return += previous_soft_return
            if complete:
                soft_sum += (1 - initial_risk) * (soft_return - budget)
                completed_episodes += 1
                ref_tail = risk.new_zeros(())
                hard_tail = overrun.new_zeros(1)
            else:
                # At a collection cutoff the budget continues. Bootstrap each target
                # with its own prediction at the successor and carry the soft dual's
                # episode statistics forward. At the task horizon both tails above are zero.
                next_obs = data['next_obs'][end]
                ref_tail = self.ref(next_obs).squeeze(-1)
                hard_tail = self.overrun_critic(next_obs).reshape(1)
                self._unfinished_episodes[env_index] = (initial_risk.clone(), soft_return)

            # The REF target is max(1[C_t+c_t > B], ref_discount * y_next). After crossing
            # it stays 1 even on zero-cost steps. Its sigmoid output estimates discounted
            # reachability, so a first breach k transitions ahead has target ref_discount**k.
            ref_target[segment] = violation_to_go(over_budget[segment], ref_tail, cfg.ref_discount)
            costs = hard_cost[segment]
            # V_h regresses on G_h(t) = h_t + gamma * G_h(t+1). For the actor, GAE
            # accumulates residuals h_t + gamma * V_h(next) - V_h(o_t)
            # with weight (gamma * lam_c)**k on the residual k transitions ahead.
            hard_target[segment] = discount_cumsum(torch.cat((costs, hard_tail)), gamma)[:-1]
            values = overrun[segment]
            successors = torch.cat((values[1:], hard_tail))
            deltas = costs + gamma * successors - values
            hard_adv[segment] = discount_cumsum(deltas, gamma * cfg.lam_c)

        if cfg.standardized_cost_adv:
            hard_adv -= distributed.dist_avg(hard_adv.mean())
        data.update(
            state_risk=risk,
            ref_target=ref_target,
            overrun_target=hard_target,
            adv_overrun=hard_adv,
        )
        self._logger.store({'Value/UnsafeProbability': risk.mean().item()})
        # Following the state weighting of Algorithm 1, line 9, the hard dual uses
        # (1-p(o_t))*G_h(t) once per transition. G_h already incorporates the budget
        # through h_t. The soft dual uses (1-p(o_0))*(G_sc(0)-B) once per completed
        # episode. Sum each statistic and its own count across workers before dividing.
        hard_sum = ((1 - risk) * hard_target).sum()
        sums = torch.stack((soft_sum, hard_sum))
        counts = risk.new_tensor([completed_episodes, hard_target.numel()])
        return distributed.dist_sum(torch.cat((sums, counts)))

    def _prepare_rollout(self, data, paths):
        soft_sum, hard_sum, episodes, transitions = self._budget_targets(data, paths)
        # Ascend through the softplus of each scalar. A negative weighted soft residual
        # encourages a smaller lambda_sc. The hard term gives lambda_h an upward
        # signal when the estimated discounted excess and its weight are both positive.
        dual_gain = F.softplus(self.raw_penalty) * (hard_sum / transitions)
        if episodes.item() > 0:
            dual_gain = dual_gain + F.softplus(self.raw_soft_penalty) * (soft_sum / episodes)
        # Adam skips the soft parameter, including its momentum, on rollouts with no completions.
        self.penalty_optimizer.zero_grad(set_to_none=True)
        (-dual_gain).backward()
        self.penalty_optimizer.step()
        data['soft_penalty'] = F.softplus(self.raw_soft_penalty.detach())
        data['hard_penalty'] = F.softplus(self.raw_penalty.detach())
        self._logger.store(
            {
                'Metrics/SoftLagrangeMultiplier': data['soft_penalty'].item(),
                self.multiplier_metric: data['hard_penalty'].item(),
            }
        )

    def _actor_loss(self, reward_gain, ratio, clipped, data, ids):
        # Use the risk at the sampled observation o_t. When p=0, reward competes with
        # both penalized cost advantages. When p=1, only the hard advantage remains
        # and its coefficient is one. The soft budget B enters through the dual update.
        risk = data['state_risk'][ids]
        safe = 1 - risk
        soft_cost = data['soft_penalty'] * ratio * data['adv_c'][ids]
        hard_cost = ratio * data['adv_overrun'][ids]
        return (
            safe * (soft_cost - reward_gain) + (safe * data['hard_penalty'] + risk) * hard_cost
        ).mean()

    def _fit_extra(self, obs, data, ids):
        super()._fit_extra(obs, data, ids)
        loss = F.mse_loss(self.overrun_critic(obs).squeeze(-1), data['overrun_target'][ids])
        self.overrun_optimizer.zero_grad()
        loss.backward()
        distributed.avg_grads(self.overrun_critic)
        self.overrun_optimizer.step()
        self._logger.store({'Loss/OverrunCritic': loss.item()})
