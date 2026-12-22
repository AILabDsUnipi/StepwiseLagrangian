"""Shared PPO updates for the on-policy reachability methods."""

from abc import abstractmethod

import torch
from torch import nn

from omnisafe.algorithms.on_policy.base.ppo import PPO
from omnisafe.common.buffer.reachability_buffer import ReachabilityBuffer
from omnisafe.utils import distributed
from omnisafe.utils.model import build_mlp_network


class ReachabilityPPO(PPO):
    """Share rollout, reward/cost critic regression, KL stopping and policy logging."""

    buffer_type = ReachabilityBuffer
    multiplier_metric = 'Metrics/MeanLagrangeMultiplier'

    def _init(self):
        if self._cfgs.algo_cfgs.cost_normalize:
            raise ValueError(
                'Reachability targets use raw step costs. Set cost_normalize to false.'
            )
        super()._init()

    def _new_head(self, output_activation):
        critic = self._cfgs.model_cfgs.critic
        head = build_mlp_network(
            [self._env.observation_space.shape[0], *critic.hidden_sizes, 1],
            critic.activation,
            output_activation,
        ).to(self._device)
        distributed.sync_params(head)
        return head

    def _init_log(self):
        super()._init_log()
        self._logger.register_key(self.multiplier_metric)

    def _update(self, epoch):
        cfg = self._cfgs.algo_cfgs
        data = self._buf.get()
        # Targets depend on the order of transitions within a path. Compute them before
        # shuffling and store one safety weight per observation (RCO's lambda or RESPO's p).
        # Every PPO pass over this rollout then uses the same targets and weights.
        self._prepare_rollout(data, self._buf.paths)
        self._buf.paths.clear()
        obs = data['obs']
        actor = self._actor_critic.actor
        with torch.no_grad():
            old_policy = actor(obs)
        actor_iters = 0
        kl = 0.0
        train_actor = True
        for _ in range(cfg.update_iters):
            for ids in torch.randperm(len(obs), device=obs.device).split(cfg.batch_size):
                batch_obs = obs[ids]
                if train_actor:
                    policy = actor(batch_obs)
                    # rho = pi_current(a_t|o_t) / pi_rollout(a_t|o_t) reweights the
                    # recorded action. The reward uses PPO's smaller surrogate gain.
                    # Each subclass supplies the safety term and its clipping rule.
                    ratio = (actor.log_prob(data['act'][ids]) - data['logp'][ids]).exp()
                    clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)
                    reward_gain = torch.minimum(
                        ratio * data['adv_r'][ids], clipped * data['adv_r'][ids]
                    )
                    loss = self._actor_loss(reward_gain, ratio, clipped, data, ids)
                    loss -= cfg.entropy_coef * policy.entropy().mean()
                    self._actor_critic.actor_optimizer.zero_grad()
                    loss.backward()
                    if cfg.use_max_grad_norm:
                        nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                    distributed.avg_grads(actor)
                    self._actor_critic.actor_optimizer.step()
                    self._logger.store(
                        {
                            'Loss/Loss_pi': loss.item(),
                            'Train/Entropy': policy.entropy().mean().item(),
                            'Train/PolicyRatio': ratio.detach(),
                            'Train/PolicyStd': actor.std,
                        }
                    )
                # A KL stop freezes the actor for the rest of the epoch. The value
                # critics and any reachability head still fit their rollout targets.
                self._update_reward_critic(batch_obs, data['target_value_r'][ids])
                self._update_cost_critic(batch_obs, data['target_value_c'][ids])
                self._fit_extra(batch_obs, data, ids)
            if train_actor:
                actor_iters += 1
                with torch.no_grad():
                    kl = distributed.dist_avg(self._policy_kl(old_policy, actor, data)).item()
                train_actor = not cfg.kl_early_stop or kl <= 1.2 * cfg.target_kl

        # RCO evaluates its dual objective with the newly fitted policy here.
        # Both RESPO variants have already updated their scalar penalties in _prepare_rollout.
        self._after_update(data)
        self._logger.store(
            {
                'Train/StopIter': actor_iters,
                'Train/KL': kl,
                'Value/Adv': data['adv_r'].mean().item(),
                'Value/AdvCost': data['adv_c'].mean().item(),
            }
        )
        # The inherited learner schedules the actor once per epoch.
        if not self._cfgs.model_cfgs.linear_lr_decay:
            return
        fraction = 1.0 - (epoch + 1) / self._cfgs.train_cfgs.epochs
        for optimizer, lr in self._scheduled_rates:
            for group in optimizer.param_groups:
                group['lr'] = lr * fraction

    @abstractmethod
    def _prepare_rollout(self, data, paths):
        """Freeze per-state weights and compute targets before fitting any networks."""

    @abstractmethod
    def _actor_loss(self, reward_gain, ratio, clipped, data, ids):
        """Combine reward and safety advantages for a set of sampled transitions."""

    def _fit_extra(self, obs, data, ids):
        """Optional critic update for methods with a separate reachability estimator."""

    def _after_update(self, data):
        """Optional multiplier update after the policy and critics have been fitted."""

    def _policy_kl(self, old_policy, actor, data):
        divergence = torch.distributions.kl_divergence(old_policy, actor(data['obs']))
        return divergence.sum(-1).mean()
