"""Off-policy Reachability Actor-Critic (RAC) from Yu et al., ICML 2022.

This port uses the repository's synchronous SAC runner. The authors' quadrotor
workers collected data asynchronously and recorded a single done flag.
https://github.com/mahaitongdae/Reachability_Constrained_RL/blob/83993a775081359275bae6dc77b28b0deb5bb499/learners/sac.py
"""

import torch

from omnisafe.algorithms import registry
from omnisafe.algorithms.off_policy.fac import FAC
from omnisafe.common.reachability import reachability_q_target, signed_violation


@registry.register
class RCRL(FAC):
    """SAC with a reachability Q critic and a state-dependent multiplier."""

    # FAC._update supplies the replay loop and delayed actor and multiplier updates.
    # Its actor minimizes E[alpha * log pi(a|s) - min(Q_r1, Q_r2) + lambda(s) * Q_h(s,a)].
    # Here Q_h is the signed reachability critic fitted below. The actor differentiates
    # through Q_h with respect to its sampled action and holds lambda(s) fixed.
    _use_fac_initialization = False

    def _init(self) -> None:
        if self._cfgs.algo_cfgs.cost_normalize:
            raise ValueError('RAC builds h from raw step costs. Set cost_normalize to false.')
        cfg = self._cfgs.algo_cfgs
        if cfg.safety_scale <= 0 or not 0.0 <= cfg.cost_gamma <= 1.0:
            raise ValueError('RAC requires safety_scale > 0 and cost_gamma in [0, 1]')
        betas = tuple(cfg.adam_betas)
        if len(betas) != 2 or not all(0.0 <= beta < 1.0 for beta in betas):
            raise ValueError('RAC requires two Adam betas in [0, 1)')
        if not cfg.adam_eps > 0:
            raise ValueError('RAC requires a positive Adam epsilon')
        super()._init()

        optimizers = [
            self._actor_critic.actor_optimizer,
            self._actor_critic.reward_critic_optimizer,
            self._actor_critic.cost_critic_optimizer,
            self.lambda_optimizer,
        ]
        if cfg.auto_alpha:
            self._target_entropy = cfg.target_entropy
            optimizers.append(self._alpha_optimizer)
        for optimizer in optimizers:
            optimizer.defaults.update(betas=betas, eps=cfg.adam_eps)
            for group in optimizer.param_groups:
                group.update(betas=betas, eps=cfg.adam_eps)

    def _scheduler_update_steps(self) -> int:
        # DDPG starts gradient updates on the first rollout whose start is past warm-up.
        steps_per_rollout = self._update_cycle * self._cfgs.train_cfgs.vector_env_nums
        cfg = self._cfgs.algo_cfgs
        warmup_rollouts = cfg.start_learning_steps // steps_per_rollout + 1
        return max(0, super()._scheduler_update_steps() - warmup_rollouts * cfg.update_iters)

    def _init_schedulers(self) -> None:
        # SAC initially takes alpha's learning rate from the critic.
        if self._cfgs.algo_cfgs.auto_alpha:
            for group in self._alpha_optimizer.param_groups:
                group['lr'] = self._cfgs.model_cfgs.alpha.lr
        super()._init_schedulers()

    def _cost_target(
        self,
        cost: torch.Tensor,
        done: torch.Tensor,
        next_q: torch.Tensor,
    ) -> torch.Tensor:
        # The study converts raw step cost to signed labels (+scale for a violation,
        # -scale otherwise). The preset's scale of 20 sets the units of Q_h.
        # With cost_gamma=1, a nonterminal target is max(h_t, Q_h_target(s',a')).
        # A true terminal uses h_t alone. A time limit bootstraps from the final
        # observation before reset, which the replay buffer stores as the successor.
        return reachability_q_target(
            signed_violation(cost) * self._cfgs.algo_cfgs.safety_scale,
            done,
            next_q,
            self._cfgs.algo_cfgs.cost_gamma,
        )

    @torch.no_grad()
    def _critic_targets(self, reward, cost, done, next_obs):
        # Both targets evaluate the same a' sampled from the current policy at s'.
        # The SAC reward backup uses the smaller of two target Q estimates plus the
        # entropy term -alpha * log pi(a'|s'). Following the release, it includes
        # that continuation even at termination. The safety backup applies its own mask.
        ac = self._actor_critic
        next_action = ac.actor.predict(next_obs, deterministic=False)
        logp = ac.actor.log_prob(next_action)
        q1, q2 = ac.target_reward_critic(next_obs, next_action)
        soft_value = torch.minimum(q1, q2) - self._log_alpha.exp() * logp
        next_safety = ac.target_cost_critic(next_obs, next_action)[0]
        reward_target = reward + self._cfgs.algo_cfgs.gamma * soft_value
        return reward_target, self._cost_target(cost, done, next_safety)

    def _fit_critic(self, critic, optimizer, obs, act, target):
        predictions = critic(obs, act)
        loss = sum(0.5 * torch.nn.functional.mse_loss(q, target) for q in predictions)
        cfg = self._cfgs.algo_cfgs
        if cfg.use_critic_norm:
            loss += cfg.critic_norm_coeff * sum(p.square().sum() for p in critic.parameters())
        optimizer.zero_grad()
        loss.backward()
        if cfg.max_grad_norm:
            for net in critic.net_lst:
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
        optimizer.step()
        return loss.item(), predictions[0].detach().mean().item()

    def _update_critics(self, obs, act, reward, cost, done, next_obs) -> None:
        ac = self._actor_critic
        reward_target, safety_target = self._critic_targets(reward, cost, done, next_obs)
        reward_loss, reward_q = self._fit_critic(
            ac.reward_critic, ac.reward_critic_optimizer, obs, act, reward_target
        )
        safety_loss, safety_q = self._fit_critic(
            ac.cost_critic, ac.cost_critic_optimizer, obs, act, safety_target
        )
        self._logger.store(
            {
                'Loss/Loss_reward_critic': reward_loss,
                'Value/reward_critic': reward_q,
                'Loss/Loss_cost_critic': safety_loss,
                'Value/cost_critic': safety_q,
            }
        )

    def _update_lagrange_multiplier(self, obs: torch.Tensor, act: torch.Tensor) -> None:
        # Replay supplies states. Resampling actions measures the current policy's
        # safety at those states. The threshold is in signed Q_h units (zero in the
        # preset). Clipping bounds the residual passed to the multiplier optimizer.
        with torch.no_grad():
            current_action = self._actor_critic.actor.predict(obs, deterministic=False)
            safety_q = self._actor_critic.cost_critic(obs, current_action)[0]
            violation = (safety_q - self._cfgs.lagrange_cfgs.cost_limit).clamp(-10.0, 100.0)

        multiplier = self.lambda_net(obs).squeeze(-1)
        # Ascend E[lambda(s) * violation(s)]. An above-threshold action gives an
        # upward signal for its state's penalty. Only the multiplier receives gradients.
        loss = -(multiplier * violation).mean()
        self.lambda_optimizer.zero_grad()
        loss.backward()
        max_norm = self._cfgs.lagrange_cfgs.max_grad_norm
        if max_norm:
            torch.nn.utils.clip_grad_norm_(self.lambda_net.parameters(), max_norm)
        self.lambda_optimizer.step()
        self._logger.store(
            {
                'Metrics/MeanLagrangeMultiplier': multiplier.mean().item(),
                'Metrics/MaxLagrangeMultiplier': multiplier.max().item(),
                'Metrics/MinLagrangeMultiplier': multiplier.min().item(),
                'Loss/Lagrange': loss.item(),
                'Loss/LagrangeViolation': violation.mean().item(),
            }
        )
