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
"""Implementation of Lagrange."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from omnisafe.utils.model import build_mlp_network
from omnisafe.typing import OmnisafeSpace
from omnisafe.utils.config import ModelConfig
from omnisafe.models.base import Activation, InitFunction
from omnisafe.utils import distributed


class Lagrange:
    """Base class for Lagrangian-base Algorithms.

    This class implements the Lagrange multiplier update and the Lagrange loss.

    ..  note::
        Any traditional policy gradient algorithm can be converted to a Lagrangian-based algorithm
        by inheriting from this class and implementing the :meth:`_loss_pi` method.

    Examples:
        >>> from omnisafe.common.lagrange import Lagrange
        >>> def loss_pi(self, data):
        ...     # implement your own loss function here
        ...     return loss

    You can also inherit this class to implement your own Lagrangian-based algorithm, with any
    policy gradient method you like in OmniSafe.

    Examples:
        >>> from omnisafe.common.lagrange import Lagrange
        >>> class CustomAlgo:
        ...     def __init(self) -> None:
        ...         # initialize your own algorithm here
        ...         super().__init__()
        ...         # initialize the Lagrange multiplier
        ...         self.lagrange = Lagrange(**self._cfgs.lagrange_cfgs)

    Args:
        cost_limit (float): The cost limit.
        lagrangian_multiplier_init (float): The initial value of the Lagrange multiplier.
        lambda_lr (float): The learning rate of the Lagrange multiplier.
        lambda_optimizer (str): The optimizer for the Lagrange multiplier.
        lagrangian_upper_bound (float or None, optional): The upper bound of the Lagrange multiplier.
            Defaults to None.

    Attributes:
        cost_limit (float): The cost limit.
        lambda_lr (float): The learning rate of the Lagrange multiplier.
        lagrangian_upper_bound (float, optional): The upper bound of the Lagrange multiplier.
            Defaults to None.
        lagrangian_multiplier (torch.nn.Parameter): The Lagrange multiplier.
        lambda_range_projection (torch.nn.ReLU): The projection function for the Lagrange multiplier.
    """

    # pylint: disable-next=too-many-arguments
    def __init__(
        self,
        cost_limit: float,
        lagrangian_multiplier_init: float,
        lambda_lr: float,
        lambda_optimizer: str,
        lagrangian_upper_bound: float | None = None,
    ) -> None:
        """Initialize an instance of :class:`Lagrange`."""
        self.cost_limit: float = cost_limit
        self.lambda_lr: float = lambda_lr
        self.lagrangian_upper_bound: float | None = lagrangian_upper_bound

        init_value = max(lagrangian_multiplier_init, 0.0)
        self.lagrangian_multiplier: torch.nn.Parameter = torch.nn.Parameter(
            torch.as_tensor(init_value),
            requires_grad=True,
        )
        self.lambda_range_projection: torch.nn.ReLU = torch.nn.ReLU()
        # fetch optimizer from PyTorch optimizer package
        assert hasattr(
            torch.optim,
            lambda_optimizer,
        ), f'Optimizer={lambda_optimizer} not found in torch.'
        torch_opt = getattr(torch.optim, lambda_optimizer)
        self.lambda_optimizer: torch.optim.Optimizer = torch_opt(
            [
                self.lagrangian_multiplier,
            ],
            lr=lambda_lr,
        )

    def compute_lambda_loss(self, mean_ep_cost: float) -> torch.Tensor:
        """Penalty loss for Lagrange multiplier.

        .. note::
            ``mean_ep_cost`` is obtained from ``self.logger.get_stats('EpCosts')[0]``, which is
            already averaged across MPI processes.

        Args:
            mean_ep_cost (float): mean episode cost.

        Returns:
            Penalty loss for Lagrange multiplier.
        """

        return -self.lagrangian_multiplier * (mean_ep_cost - self.cost_limit)

    def update_lagrange_multiplier(self, Jc: float) -> None:
        r"""Update Lagrange multiplier (lambda).

        We update the Lagrange multiplier by minimizing the penalty loss, which is defined as:

        .. math::

            \lambda ^{'} = \lambda + \eta \cdot (J_C - J_C^*)

        where :math:`\lambda` is the Lagrange multiplier, :math:`\eta` is the learning rate,
        :math:`J_C` is the mean episode cost, and :math:`J_C^*` is the cost limit.

        Args:
            Jc (float): mean episode cost.
        """
        self._step(self.compute_lambda_loss(Jc))

    def _step(self, lambda_loss: torch.Tensor) -> None:
        """Apply the scalar optimizer and project onto the configured multiplier range."""
        self.lambda_optimizer.zero_grad()
        lambda_loss.backward()
        self.lambda_optimizer.step()
        self.lagrangian_multiplier.data.clamp_(
            0.0,
            self.lagrangian_upper_bound,
        )  # enforce: lambda in [0, inf]


class LagrangeNetwork(nn.Module):
    """Nonnegative stepwise multiplier, optionally conditioned on the action."""

    def __init__(
        self,
        obs_space: OmnisafeSpace,
        act_space: OmnisafeSpace,
        model_cfgs: ModelConfig,
        *,
        w_actions: bool,
    ) -> None:
        super().__init__()
        self.w_actions = w_actions
        cfg = model_cfgs.lagrange_multiplier
        self._output_coef = cfg.output_coef
        input_size = obs_space.shape[0] + (act_space.shape[0] if w_actions else 0)
        self.lagrangian_multiplier = build_mlp_network(
            sizes=[input_size, *cfg.hidden_sizes, 1],
            activation=cfg.activation,
            output_activation=cfg.output_activation,
            weight_initialization_mode=model_cfgs.weight_initialization_mode,
        )

    def update_lagrange_multiplier(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        residual: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        batch_size: int,
        update_iters: int,
        logger,
    ) -> None:
        """Perform dual ascent with fixed rollout residuals.

        Use a single value per transition. Keeping the multiplier and the residual
        one-dimensional avoids accidentally broadcasting to a batch-by-batch matrix.
        """
        batches = DataLoader(
            TensorDataset(obs, act, residual.detach()), batch_size=batch_size, shuffle=True,
        )
        for _ in range(update_iters):
            for states, actions, errors in batches:
                optimizer.zero_grad()
                multipliers = self(states, actions).squeeze(-1)
                loss = -(multipliers * errors).mean()
                loss.backward()
                distributed.avg_grads(self)
                optimizer.step()
                logger.store({
                    'Metrics/LagrangeMultiplier': multipliers.mean().item(),
                    'Metrics/LagrangeMultiplierMin': multipliers.min().item(),
                    'Metrics/LagrangeMultiplierMax': multipliers.max().item(),
                    'Metrics/LagrangeMultiplierLoss': loss.item(),
                })

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """
        Returns the predicted lambda(s).

        Args:
            obs (torch.Tensor): Observation from environments.
            act (torch.Tensor): Agent's action.
        """
        inputs = obs
        if self.w_actions is True:
            inputs = torch.concat([inputs, act], dim=-1)

        outputs = self.lagrangian_multiplier(inputs)

        return outputs * self._output_coef

    def predict(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """
        Returns the predicted lambda(s) without gradients.

        Args:
            obs (torch.Tensor): Observation from environments.
            act (torch.Tensor): Agent's action.
        """

        with torch.no_grad():
            lambdas = self(obs, act)

        return lambdas


class StateWiseMultiplier(nn.Module):
    """
    State-wise Lagrange Multiplier Network for FAC.
    Approximates lambda(s) to enforce state-wise safety constraints.
    """

    def __init__(
            self,
            obs_dim: int,
            hidden_sizes: list[int],
            activation: Activation = 'elu',
            output_activation: Activation = 'softplus',
            weight_initialization_mode: InitFunction = 'orthogonal',
    ):
        super().__init__()

        # Build MLP
        self.net: nn.Module = build_mlp_network(
            sizes=[obs_dim, *hidden_sizes, 1],
            activation=activation,
            output_activation=output_activation,
            weight_initialization_mode=weight_initialization_mode,
        )

        # 2. Fix the Output Layer (FAC uses gain=1.0)
        # We find the last Linear layer in the Sequential container
        last_linear_layer = None
        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                last_linear_layer = module

        # Overwrite the initialization for the last layer only
        if last_linear_layer and weight_initialization_mode != 'he_normal':
            nn.init.orthogonal_(last_linear_layer.weight, gain=1.0)
            nn.init.constant_(last_linear_layer.bias, 0.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)
