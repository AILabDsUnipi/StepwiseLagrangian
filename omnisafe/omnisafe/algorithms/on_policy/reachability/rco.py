"""On-policy reachability-constrained optimization from Yu et al., Appendix C.3.

Algorithm 2 and Table 2 describe the Safety Gym variant.
https://proceedings.mlr.press/v162/yu22d/yu22d.pdf#page=17
"""

import torch

from omnisafe.algorithms import registry
from omnisafe.algorithms.on_policy.reachability.reachability_ppo import ReachabilityPPO
from omnisafe.common.reachability import maximum_to_go, signed_violation
from omnisafe.utils import distributed
from omnisafe.utils.math import discount_cumsum


@registry.register
class RCO(ReachabilityPPO):
    """On-policy RCRL from Yu et al., Appendix C.3, Algorithm 2."""

    def _init(self):
        super()._init()
        self.multiplier = self._new_head('softplus')
        lr = self._cfgs.algo_cfgs.multiplier_lr
        self.dual_optimizer = torch.optim.Adam(self.multiplier.parameters(), lr=lr)
        self._extra_checkpoint = {'lambda_net': self.multiplier}
        critic_lr = self._cfgs.model_cfgs.critic.lr
        self._scheduled_rates = [
            (self.dual_optimizer, lr),
            (self._actor_critic.reward_critic_optimizer, critic_lr),
            (self._actor_critic.cost_critic_optimizer, critic_lr),
        ]

    @torch.no_grad()
    def _prepare_rollout(self, data, paths):
        cfg = self._cfgs.algo_cfgs
        # Yu et al. used obstacle distance in Safety Gym. The study's binary feedback gives
        # h=+1 on a costly step and -1 otherwise. Zero is the feasibility boundary.
        h = signed_violation(data['cost'])
        # The softplus network supplies a nonnegative lambda(o_t) for each sampled
        # observation. Store it before the policy update so PPO treats it as a fixed weight.
        data['multiplier'] = self.multiplier(data['obs']).squeeze(-1)
        safety_value = data['value_c']
        for segment, _, complete in paths:
            end = segment.stop - 1
            # The critic fits the worst h still to come, including this transition.
            # At termination or the time limit the last h closes the path. At an epoch
            # cutoff inside an episode, V_h(next_obs) estimates the unobserved suffix.
            tail = h[end] if complete else self._actor_critic.cost_critic(data['next_obs'][end])[0]
            data['target_value_c'][segment] = maximum_to_go(h[segment], tail)
            # Appendix C.3 specifies GAE. Here delta_t = max(h_t, V_h(next)) - V_h(o_t).
            # The value target above is an undiscounted maximum. In the advantage,
            # the residual k steps ahead carries weight (cost_gamma * lam_c)**k.
            next_value = torch.cat((safety_value[segment][1:], tail.reshape(1)))
            residual = torch.maximum(h[segment], next_value) - safety_value[segment]
            data['adv_c'][segment] = discount_cumsum(residual, cfg.cost_gamma * cfg.lam_c)

    def _actor_loss(self, reward_gain, ratio, clipped, data, ids):
        cost_loss = RCO._safety_surrogate(ratio, clipped, data['adv_c'][ids])
        return (data['multiplier'][ids] * cost_loss - reward_gain).mean()

    @staticmethod
    def _safety_surrogate(ratio, clipped, advantage):
        # The paper leaves the clipping sign implicit. Taking the larger cost surrogate
        # keeps clipping from making an increase in predicted danger look smaller.
        return torch.maximum(ratio * advantage, clipped * advantage)

    def _after_update(self, data):
        # Algorithm 2, steps 6–7. Recompute the action ratios after PPO. Dual ascent
        # maximizes mean(lambda(o_t) * safety_t) with the ratios and advantages fixed.
        # A positive surrogate gives an upward learning signal for lambda at that observation.
        with torch.no_grad():
            actor = self._actor_critic.actor
            actor(data['obs'])
            ratio = (actor.log_prob(data['act']) - data['logp']).exp()
            clip = self._cfgs.algo_cfgs.clip
            safety = RCO._safety_surrogate(ratio, ratio.clamp(1 - clip, 1 + clip), data['adv_c'])
        multiplier = self.multiplier(data['obs']).squeeze(-1)
        loss = -(multiplier * safety).mean()
        self.dual_optimizer.zero_grad()
        loss.backward()
        distributed.avg_grads(self.multiplier)
        self.dual_optimizer.step()
        self._logger.store({'Metrics/MeanLagrangeMultiplier': multiplier.mean().item()})
