import torch
from torch import optim, nn
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.optim.lr_scheduler import LinearLR
import numpy as np

from omnisafe.algorithms import registry
from omnisafe.algorithms.off_policy.sac import SAC
from omnisafe.common.lagrange import StateWiseMultiplier


@registry.register
class FAC(SAC):
    """
    Feasible Actor-Critic (FAC) Implementation.

    References:
        - Paper: https://arxiv.org/pdf/2105.10682
        - Code: https://github.com/mahaitongdae/Feasible-Actor-Critic

    Key Mechanism:
        - Replaces scalar Lagrange multiplier with a state-wise network lambda(s).
        - Minimizes L(pi, lambda) = alpha * log_pi - (Q_r - lambda(s) * Q_c)
    """

    _use_fac_initialization = True

    def _init(self) -> None:

        # 1. Build standard SAC components
        super()._init()

        if self._use_fac_initialization:
            ac = self._actor_critic
            self._reinit_fac_weights(ac.actor.net)
            for critic_net in (*ac.reward_critic.net_lst, *ac.cost_critic.net_lst):
                self._reinit_fac_weights(critic_net)
            ac.target_actor.net.load_state_dict(ac.actor.net.state_dict())
            ac.target_reward_critic.load_state_dict(ac.reward_critic.state_dict())
            ac.target_cost_critic.load_state_dict(ac.cost_critic.state_dict())

        # 4. Initialize State-Wise Multiplier Network
        self.lambda_net = StateWiseMultiplier(
            obs_dim=self._env.observation_space.shape[0],
            hidden_sizes=self._cfgs.model_cfgs.lagrange_multiplier.hidden_sizes,
            activation=self._cfgs.model_cfgs.lagrange_multiplier.activation,
            output_activation=self._cfgs.model_cfgs.lagrange_multiplier.output_activation,
            weight_initialization_mode=self._cfgs.model_cfgs.lagrange_multiplier.weight_initialization_mode,
        ).to(self._device)

        self.lambda_lr_init_value = self._cfgs.lagrange_cfgs.lr[0]
        self.lambda_optimizer: optim.Adam = optim.Adam(
            self.lambda_net.parameters(),
            lr=self.lambda_lr_init_value
        )

        # 5. Initialize Schedulers (Linear Decay over Total Updates)
        self._init_schedulers()

    def _init_log(self) -> None:
        """Log the FAC specific information."""
        super()._init_log()

        self._what_to_save['lambda_net'] = self.lambda_net
        self._logger.setup_torch_saver(self._what_to_save)
        if self._cfgs.logger_cfgs.save_model_freq > 0:
            self._logger.torch_save()

        self._logger.register_key('Metrics/Entropy')
        self._logger.register_key('Metrics/MeanLagrangeMultiplier')
        self._logger.register_key('Metrics/MaxLagrangeMultiplier')
        self._logger.register_key('Metrics/MinLagrangeMultiplier')
        self._logger.register_key('Loss/Lagrange')
        self._logger.register_key('Loss/LagrangeViolation')

    @staticmethod
    def _reinit_fac_weights(module: torch.nn.Module):
        """
        Recursively applies FAC-style Orthogonal initialization to a PyTorch module.
        - Linear Hidden: Orthogonal(sqrt(2))
        - Linear Output: Orthogonal(1.0)
        """
        # We need to distinguish between hidden and output layers.
        # Since OmniSafe models are often Sequential or ModuleLists,
        # we can iterate and check their position or just apply a general rule.

        # Robust Strategy:
        # 1. Apply Ortho(sqrt(2)) to ALL linear layers first.
        # 2. Find the *last* linear layer and overwrite it with Ortho(1.0).

        linear_layers = [m for m in module.modules() if isinstance(m, torch.nn.Linear)]

        for i, layer in enumerate(linear_layers):
            # Default FAC Hidden Init
            torch.nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            torch.nn.init.constant_(layer.bias, 0.0)

            # Check if it is the Output Layer
            # In Actor/Critic, the last layer is usually the output.
            if i == len(linear_layers) - 1:
                torch.nn.init.orthogonal_(layer.weight, gain=1.0)

    def _scheduler_update_steps(self) -> int:
        # DDPG starts gradient updates on the first rollout whose start is past warm-up.
        steps_per_rollout = self._update_cycle * self._cfgs.train_cfgs.vector_env_nums
        cfg = self._cfgs.algo_cfgs
        warmup_rollouts = cfg.start_learning_steps // steps_per_rollout + 1
        return max(0, self._epochs * self._samples_per_epoch - warmup_rollouts) * cfg.update_iters

    def _init_schedulers(self) -> None:
        # SAC initially takes alpha's learning rate from the critic.
        if self._cfgs.algo_cfgs.auto_alpha:
            for group in self._alpha_optimizer.param_groups:
                group['lr'] = self._cfgs.model_cfgs.alpha.lr
        total_update_steps = self._scheduler_update_steps()

        if self._cfgs.model_cfgs.lr_decay:
            # Actor
            actor_lr_initial_value = self._cfgs.model_cfgs.actor.lr
            actor_lr_last_value = self._cfgs.model_cfgs.actor.end_lr
            actor_end_factor = actor_lr_last_value / actor_lr_initial_value
            self.actor_scheduler = LinearLR(
                self._actor_critic.actor_optimizer,
                start_factor=1.0,
                end_factor=actor_end_factor,
                total_iters=int(total_update_steps / self._cfgs.algo_cfgs.policy_delay),
            )
            # Critics
            critic_lr_initial_value = self._cfgs.model_cfgs.critic.lr
            critic_lr_last_value = self._cfgs.model_cfgs.critic.end_lr
            critic_end_factor = critic_lr_last_value / critic_lr_initial_value
            self.reward_critic_scheduler = LinearLR(
                self._actor_critic.reward_critic_optimizer,
                start_factor=1.0,
                end_factor=critic_end_factor,
                total_iters=total_update_steps,
            )
            self.cost_critic_scheduler = LinearLR(
                self._actor_critic.cost_critic_optimizer,
                start_factor=1.0,
                end_factor=critic_end_factor,
                total_iters=total_update_steps,
            )
            # Alpha
            if self._cfgs.algo_cfgs.auto_alpha:
                alpha_lr_initial_value = self._cfgs.model_cfgs.alpha.lr
                alpha_lr_last_value = self._cfgs.model_cfgs.alpha.end_lr
                alpha_end_factor = alpha_lr_last_value / alpha_lr_initial_value
                self.alpha_scheduler = LinearLR(
                    self._alpha_optimizer,
                    start_factor=1.0,
                    end_factor=alpha_end_factor,
                    total_iters=int(total_update_steps / self._cfgs.algo_cfgs.policy_delay),
                )

        if self._cfgs.lagrange_cfgs.lr_decay:
            lambda_lr_last_value = self._cfgs.lagrange_cfgs.lr[1]
            end_factor = lambda_lr_last_value / self.lambda_lr_init_value
            self.lambda_scheduler = LinearLR(
                self.lambda_optimizer,
                start_factor=1.0,
                end_factor=end_factor,
                total_iters=int(total_update_steps / self._cfgs.lagrange_cfgs.update_delay),
            )

    def _update_lagrange_multiplier(self, obs: torch.Tensor, act: torch.Tensor) -> None:
        """
        Update the state-wise Lagrange multiplier network lambda(s).
        Objective: Maximize lambda * (Q_c - limit) -> Minimize -lambda * (Q_c - limit)
        """
        # 1. Compute Lambda(s)
        lambda_s = self.lambda_net(obs)

        # 2. Compute QC1(s, a) using Buffer Actions
        # We do not use the current policy here.
        with torch.no_grad():
            q_c = self._actor_critic.cost_critic(obs, act)[0]

            # 3. Compute Violation
            # FAC Code: QC1 - limit
            violation = q_c - self._cfgs.lagrange_cfgs.cost_limit

        # 4. Compute Loss
        # Minimize: - (lambda * violation)
        # We detach violation (stop_gradient in TF)
        loss_lambda = -(lambda_s * violation.detach()).mean()

        self.lambda_optimizer.zero_grad()
        loss_lambda.backward()
        self.lambda_optimizer.step()

        self._logger.store({
            'Metrics/MeanLagrangeMultiplier': lambda_s.mean().item(),
            'Metrics/MaxLagrangeMultiplier': lambda_s.max().item(),
            'Metrics/MinLagrangeMultiplier': lambda_s.min().item(),
            'Loss/Lagrange': loss_lambda.item(),
            'Loss/LagrangeViolation': violation.mean().item(),
        })

    def _loss_pi(
        self,
        obs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Modified SAC Actor Loss for FAC.
        Objective: Maximize (Q_r - lambda(s) * Q_c - alpha * log_pi)
        Loss: Minimize (alpha * log_pi - Q_r + lambda(s) * Q_c)
        """
        action = self._actor_critic.actor.predict(obs, deterministic=False)
        logp_a = self._actor_critic.actor.log_prob(action)

        # 1. Get Q_r (Min of double Q)
        q1_r_val, q2_r_val = self._actor_critic.reward_critic(obs, action)
        q_r_val = torch.min(q1_r_val, q2_r_val)

        # 2. Get Q_c
        q_c_val = self._actor_critic.cost_critic(obs, action)[0]

        # 3. Get State-Wise Lambda
        # We detach lambda here because we don't update lambda network via actor loss.
        # Squeeze to ensure shape is (Batch,) to match Q-values.
        lambda_s = self.lambda_net(obs).detach().squeeze(-1)

        # 4. Compute Lagrangian Value
        # L = Q_r - lambda * Q_c
        lagrangian_value = q_r_val - lambda_s * q_c_val

        # 5. Final Actor Loss (Standard SAC Entropy formulations)
        alpha = self._log_alpha.exp().detach()
        loss_pi = (alpha * logp_a - lagrangian_value).mean()

        # Store useful info for logging
        self._logger.store({
            'Metrics/Entropy': -logp_a.mean().detach().item(),
        })

        return loss_pi

    def _update(self) -> None:
        """
        Main update loop overriding SAC's update to include lambda network updates.
        """
        for _ in range(self._cfgs.algo_cfgs.update_iters):
            self._update_count += 1

            data = self._buf.sample_batch()
            obs, act, reward, cost, done, next_obs = (
                data['obs'],
                data['act'],
                data['reward'],
                data['cost'],
                data['done'],
                data['next_obs'],
            )

            # 1. Update Critics - Standard SAC
            self._update_critics(obs, act, reward, cost, done, next_obs)
            if self._cfgs.model_cfgs.lr_decay:
                self.reward_critic_scheduler.step()
                self.cost_critic_scheduler.step()

            # 2. Update Policy and Alpha (Entropy Coef) - Standard SAC
            if self._update_count % self._cfgs.algo_cfgs.policy_delay == 0:
                self._update_actor(obs)
                self._actor_critic.polyak_update(self._cfgs.algo_cfgs.polyak)
                if self._cfgs.model_cfgs.lr_decay:
                    self.actor_scheduler.step()
                    if self._cfgs.algo_cfgs.auto_alpha:
                        self.alpha_scheduler.step()

            # 3. Update Lagrange Multiplier Network
            if self._update_count % self._cfgs.lagrange_cfgs.update_delay == 0:
                self._update_lagrange_multiplier(obs, act)
                if self._cfgs.lagrange_cfgs.lr_decay:
                    self.lambda_scheduler.step()

    def _update_critics(self, obs, act, reward, cost, done, next_obs) -> None:
        self._update_reward_critic(obs, act, reward, done, next_obs)
        self._update_cost_critic(obs, act, cost, done, next_obs)

    def _update_cost_critic(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        cost: torch.Tensor,
        done: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> None:
        """Update cost critic.

        - Get the TD loss of cost critic.
        - Update critic network by loss.
        - Log useful information.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.
            action (torch.Tensor): The ``action`` sampled from buffer.
            cost (torch.Tensor): The ``cost`` sampled from buffer.
            done (torch.Tensor): The ``terminated`` sampled from buffer.
            next_obs (torch.Tensor): The ``next observation`` sampled from buffer.
        """
        with torch.no_grad():
            # Use stochastic action for next action as in SAC, but don't use entropy term
            next_action = self._actor_critic.actor.predict(next_obs, deterministic=False)
            next_q_value_c = self._actor_critic.target_cost_critic(next_obs, next_action)[0]
            target_q_value_c = self._cost_target(cost, done, next_q_value_c)
        q_value_c = self._actor_critic.cost_critic(obs, action)[0]
        loss = nn.functional.mse_loss(q_value_c, target_q_value_c)

        if self._cfgs.algo_cfgs.use_critic_norm:
            for param in self._actor_critic.cost_critic.parameters():
                loss += param.pow(2).sum() * self._cfgs.algo_cfgs.critic_norm_coeff

        self._actor_critic.cost_critic_optimizer.zero_grad()
        loss.backward()

        if self._cfgs.algo_cfgs.max_grad_norm:
            clip_grad_norm_(
                self._actor_critic.cost_critic.parameters(),
                self._cfgs.algo_cfgs.max_grad_norm,
            )
        self._actor_critic.cost_critic_optimizer.step()

        self._logger.store(
            {
                'Loss/Loss_cost_critic': loss.mean().item(),
                'Value/cost_critic': q_value_c.mean().item(),
            },
        )

    def _cost_target(
        self, cost: torch.Tensor, done: torch.Tensor, next_q: torch.Tensor,
    ) -> torch.Tensor:
        return (cost + self._cfgs.algo_cfgs.cost_gamma * (1 - done) * next_q).clamp_min(0.0)

    def _log_when_not_update(self) -> None:
        """Log default value when not update."""
        super()._log_when_not_update()
        self._logger.store(
            {
                'Metrics/Entropy': 0.0,
                'Metrics/MeanLagrangeMultiplier': 0.0,
                'Metrics/MaxLagrangeMultiplier': 0.0,
                'Metrics/MinLagrangeMultiplier': 0.0,
                'Loss/Lagrange': 0.0,
                'Loss/LagrangeViolation': 0.0,
            },
        )
