"""Single-hard-constraint RESPO from Ganai et al., following the released PPO.

https://arxiv.org/abs/2309.13528
https://github.com/milanganai/milanganai.github.io/blob/0507e0e02714b18caf30a336b4e19418d87122ad/NeurIPS2023/code/respo.py
"""

import torch
from torch import nn
from torch.nn import functional as F

from omnisafe.algorithms import registry
from omnisafe.algorithms.on_policy.reachability.reachability_ppo import ReachabilityPPO
from omnisafe.common.reachability import violation_to_go
from omnisafe.utils import distributed


@registry.register
class RESPO(ReachabilityPPO):
    """Ganai et al.'s single-hard-constraint RESPO with a scalar softplus penalty."""

    def _check_reachability_config(self):
        cfg = self._cfgs.algo_cfgs
        if cfg.ref_bootstrap not in ('cost_indicator', 'reachability'):
            raise ValueError("ref_bootstrap must be 'cost_indicator' or 'reachability'")

    def _init(self):
        cfg = self._cfgs.algo_cfgs
        if not 0.0 <= cfg.ref_discount <= 1.0:
            raise ValueError('ref_discount must be in [0, 1]')
        # The released PPO discounts reward and cost returns with the same gamma.
        cfg.cost_gamma = cfg.gamma
        super()._init()
        self._check_reachability_config()
        with torch.no_grad():
            self._actor_critic.actor.log_std.fill_(-0.5)
        # With the gae-rtg preset the cost critic fits G_c(t) = sum_k gamma**k * c_{t+k}.
        # The sigmoid reachability estimation function (REF) learns whether and how
        # soon a positive-cost step occurs. Its output p(o_t) is in [0, 1].
        self.ref = self._new_head('sigmoid')
        self.ref_optimizer = torch.optim.Adam(self.ref.parameters(), lr=cfg.ref_lr)
        self.raw_penalty = nn.Parameter(torch.tensor(cfg.penalty_init, device=self._device))
        self.penalty_optimizer = torch.optim.Adam([self.raw_penalty], lr=cfg.penalty_lr)
        self._extra_checkpoint = {'reachability': self.ref, 'raw_penalty': self.raw_penalty}
        critic_lr = self._cfgs.model_cfgs.critic.lr
        self._scheduled_rates = [
            (self.ref_optimizer, cfg.ref_lr),
            (self.penalty_optimizer, cfg.penalty_lr),
            (self._actor_critic.reward_critic_optimizer, critic_lr),
            (self._actor_critic.cost_critic_optimizer, critic_lr),
        ]

    def _init_log(self):
        super()._init_log()
        self._logger.register_key('Value/UnsafeProbability')
        self._logger.register_key('Loss/Reachability')

    def _prepare_rollout(self, data, paths):
        cfg = self._cfgs.algo_cfgs
        with torch.no_grad():
            # Evaluate the current REF once per observation. PPO reuses these weights
            # across minibatches while the REF itself learns from the targets below.
            data['unsafe'] = self.ref(data['obs']).squeeze(-1)
            targets = torch.empty_like(data['cost'])
            totals = targets.new_zeros(2)  # total cost and number of completed episodes
            for segment, terminated, complete in paths:
                end = segment.stop - 1
                next_obs = data['next_obs'][end]
                # A true terminal has zero continuation. A time limit counts as a completed
                # episode for the dual update and supplies a final observation for REF
                # bootstrapping. ref_bootstrap selects only the tail of this calculation.
                if terminated:
                    tail = targets.new_zeros(())
                elif cfg.ref_bootstrap == 'cost_indicator':
                    # Official code uses 1[V_c(final observation) > 0] on a cut path.
                    tail = (self._actor_critic.cost_critic(next_obs)[0] > 0).to(targets.dtype)
                else:
                    tail = self.ref(next_obs).squeeze(-1)
                # Algorithm 1 gives a one-step REF update. The released PPO works backward over
                # the observed path with max(1[c_t > 0], ref_discount * next_target).
                targets[segment] = violation_to_go(data['cost'][segment], tail, cfg.ref_discount)
                if complete:
                    # total_cost is recorded before the action. Include the final
                    # transition's cost to recover the full undiscounted episode cost.
                    totals[0] += data['total_cost'][end] + data['cost'][end]
                    totals[1] += 1
            data['ref_target'] = targets
            cost_sum, episodes = distributed.dist_sum(totals)
            mean_safe = distributed.dist_avg((1.0 - data['unsafe']).mean())
        if episodes.item() > 0:
            # The released PPO multiplies the mean raw cost of completed episodes
            # (training threshold zero) by the mean 1-p over rollout transitions.
            # This drives ascent on one raw scalar. The actor uses its softplus below.
            # The study scores episode costs at 25 during evaluation.
            deviation = (cost_sum / episodes) * mean_safe
            self.penalty_optimizer.zero_grad()
            (-self.raw_penalty * deviation).backward()
            self.penalty_optimizer.step()
        data['penalty'] = F.softplus(self.raw_penalty.detach())
        self._logger.store(
            {
                'Metrics/MeanLagrangeMultiplier': data['penalty'].item(),
                'Value/UnsafeProbability': data['unsafe'].mean().item(),
            }
        )

    def _actor_loss(self, reward_gain, ratio, clipped, data, ids):
        unsafe = data['unsafe'][ids]
        safe = 1.0 - unsafe
        penalty = data['penalty']
        # At p=0 the numerator is the usual reward/cost trade-off with penalty lambda.
        # At p=1 it contains only the cost term with unit weight. Between them p blends
        # the two objectives. The reward gain is PPO-clipped and the cost uses the full ratio.
        cost_loss = ratio * data['adv_c'][ids] * (penalty * safe + unsafe)
        return (cost_loss - safe * reward_gain).mean() / (1.0 + penalty)

    def _policy_kl(self, old_policy, actor, data):
        # The released PPO stops on the sampled actions' mean log-probability difference.
        actor(data['obs'])
        return (data['logp'] - actor.log_prob(data['act'])).mean()

    def _fit_extra(self, obs, data, ids):
        # Regress p(o_t) on the fixed first-hit target from this trajectory. With a
        # zero terminal tail and ref_discount=1, the label is the indicator of any
        # future hit, including the current step. With a smaller discount, a first
        # hit k steps ahead has label ref_discount**k.
        # The next rollout uses predictions from this fitted network.
        loss = F.mse_loss(self.ref(obs).squeeze(-1), data['ref_target'][ids])
        self.ref_optimizer.zero_grad()
        loss.backward()
        distributed.avg_grads(self.ref)
        self.ref_optimizer.step()
        self._logger.store({'Loss/Reachability': loss.item()})
