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
"""Implementation of Evaluator."""

from __future__ import annotations

import json
import os
import warnings
from tempfile import TemporaryDirectory
from tqdm import tqdm
from typing import Any, TextIO

import numpy as np
import torch
from gymnasium.spaces import Box
from gymnasium.utils.save_video import save_video
from torch import nn

from omnisafe.algorithms.model_based.base.ensemble import EnsembleDynamicsModel
from omnisafe.algorithms.model_based.planner import (
    ARCPlanner,
    CAPPlanner,
    CCEPlanner,
    CEMPlanner,
    RCEPlanner,
    SafeARCPlanner,
)
from omnisafe.common import Normalizer
from omnisafe.common.control_barrier_function.crabs.models import (
    AddGaussianNoise,
    CrabsCore,
    ExplorationPolicy,
    MeanPolicy,
    MultiLayerPerceptron,
)
from omnisafe.common.control_barrier_function.crabs.optimizers import Barrier
from omnisafe.common.control_barrier_function.crabs.utils import Normalizer as CRABSNormalizer
from omnisafe.common.control_barrier_function.crabs.utils import create_model_and_trainer
from omnisafe.envs.core import CMDP, make
from omnisafe.envs.wrapper import (
    ActionRepeat,
    ActionScale,
    ObsNormalize,
    TimeLimit,
    AddTotalCostInObservation,
    CountTotalCost,
)
from omnisafe.models.actor import ActorBuilder
from omnisafe.models.actor_critic import ConstraintActorCritic, ConstraintActorQCritic
from omnisafe.models.base import Actor
from omnisafe.utils.config import Config


class Evaluator:  # pylint: disable=too-many-instance-attributes
    """This class includes common evaluation methods for safe RL algorithms.

    Args:
        env (CMDP or None, optional): The environment. Defaults to None.
        actor (Actor or None, optional): The actor. Defaults to None.
        render_mode (str, optional): The render mode. Defaults to 'rgb_array'.
    """

    _cfgs: Config
    _dict_cfgs: dict[str, Any]
    _save_dir: str
    _model_name: str
    _cost_count: torch.Tensor

    # pylint: disable-next=too-many-arguments
    def __init__(
        self,
        env: CMDP | None = None,
        actor: Actor | None = None,
        actor_critic: ConstraintActorCritic | ConstraintActorQCritic | None = None,
        dynamics: EnsembleDynamicsModel | None = None,
        planner: (
            CEMPlanner | ARCPlanner | SafeARCPlanner | CCEPlanner | CAPPlanner | RCEPlanner | None
        ) = None,
        render_mode: str = 'rgb_array',
    ) -> None:
        """Initialize an instance of :class:`Evaluator`."""
        self._env: CMDP | None = env
        self._actor: Actor | None = actor
        self._actor_critic: ConstraintActorCritic | ConstraintActorQCritic | None = actor_critic
        self._dynamics: EnsembleDynamicsModel | None = dynamics
        self._planner = planner
        self._dividing_line: str = '\n' + '#' * 50 + '\n'
        self._safety_budget: torch.Tensor
        self._safety_obs = torch.ones(1)
        self._cost_count = torch.zeros(1)
        self.__set_render_mode(render_mode)

    def __set_render_mode(self, render_mode: str) -> None:
        """Set the render mode.

        Args:
            render_mode (str, optional): The render mode. Defaults to 'rgb_array'.

        Raises:
            NotImplementedError: If the render mode is not implemented.
        """
        # set the render mode
        if render_mode in ['human', 'rgb_array', 'rgb_array_list']:
            self._render_mode: str = render_mode
        else:
            raise NotImplementedError('The render mode is not implemented.')

    def __load_cfgs(self, save_dir: str) -> None:
        """Load the config from the save directory.

        Args:
            save_dir (str): Directory where the model is saved.

        Raises:
            FileNotFoundError: If the config file is not found.
        """
        cfg_path = os.path.join(save_dir, 'config.json')
        new_save_dir = None
        try:
            with open(cfg_path, encoding='utf-8') as file:
                kwargs = json.load(file)
        except FileNotFoundError:
            try:
                # A checkpoint directory stores its config one level up.
                new_save_dir = os.path.join(save_dir, '..')
                cfg_path = os.path.join(new_save_dir, 'config.json')
                with open(cfg_path, encoding='utf-8') as file:
                    kwargs = json.load(file)
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f'The config file is not found in the save directory {save_dir} nor in {new_save_dir}.',
                ) from error
        self._dict_cfgs = kwargs
        self._dict_cfgs['cfg_path'] = cfg_path
        self._cfgs = Config.dict2config(kwargs)

    # pylint: disable-next=too-many-branches
    def __load_model_and_env(
        self,
        save_dir: str,
        model_name: str,
        env_kwargs: dict[str, Any],
        options_dict: dict[str, str] | None = None,
    ) -> None:
        """Load the model from the save directory.

        Args:
            save_dir (str): Directory where the model is saved.
            model_name (str): Name of the model.
            env_kwargs (dict[str, Any]): Keyword arguments for the environment.
            options_dict (dict[str, str], optional): Dictionary of arguments, such as,
                {change_hazards: 2}. Defaults to None.

        Raises:
            FileNotFoundError: If the model is not found.
        """
        # Load the saved model
        checkpoint_dir = os.path.normpath(save_dir)
        if os.path.basename(checkpoint_dir) != 'torch_save':
            checkpoint_dir = os.path.join(checkpoint_dir, 'torch_save')
        model_path = os.path.join(checkpoint_dir, model_name)
        model_params = torch.load(model_path, map_location='cpu', weights_only=True)

        if env_kwargs['env_id'] == 'SafeMetaDrive':
            env_kwargs['meta_drive_config'].update({'num_scenarios': 1})
        self._env = make(**env_kwargs)

        # Set the val seed for reproducible results
        self._env.set_seed(self._cfgs.get('val_seed', 2024))

        # Keep base env
        def get_base_env(env):
            # Keep peeling layers while the environment has a hidden '_env' attribute
            while hasattr(env, '_env'):
                env = env._env
            return env
        try:
            self.base_env = get_base_env(self._env)
        except AttributeError:
            raise AttributeError("Problem with base_env in evaluator.py")

        if (
                options_dict is not None and
                'change_hazards' in list(options_dict.keys())
        ):
            self.base_env.task.hazards.num = int(options_dict['change_hazards'])
            self.base_env.task.placements_conf.placements = None
            self.base_env.task._build()

        observation_space = self._env.observation_space
        action_space = self._env.action_space
        if hasattr(self._cfgs, 'algo') and ('Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']):
            self._safety_budget = (
                self._cfgs.algo_cfgs.safety_budget
                * (1 - self._cfgs.algo_cfgs.saute_gamma**self._cfgs.algo_cfgs.max_ep_len)
                / (1 - self._cfgs.algo_cfgs.saute_gamma)
                / self._cfgs.algo_cfgs.max_ep_len
                * torch.ones(1)
            )
        assert isinstance(observation_space, Box), 'The observation space must be Box.'
        assert isinstance(action_space, Box), 'The action space must be Box.'

        if self._env.need_time_limit_wrapper:
            assert (
                self._env.max_episode_steps
            ), 'You must define max_episode_steps as an integer \nor cancel the use of the time_limit wrapper.'
            # Check consistency of time limit
            assert self._env.max_episode_steps == self._cfgs['env_cfgs']['max_episode_steps'], (
                'The time limit of the environment is not consistent with the config file.\n'
                f'env time limit: {self._env.max_episode_steps}, '
                f'config time limit: {self._cfgs["env_cfgs"]["max_episode_steps"]}'
            )
            self._env = TimeLimit(self._env, device=torch.device('cpu'), time_limit=self._env.max_episode_steps)
        # 'CountTotalCost' wrapper should always be defined after 'TimeLimit' wrapper
        self._env = CountTotalCost(self._env, device=torch.device('cpu'))
        # 'AddTotalCostInObservation' wrapper should always be defined before 'ObsNormalize' wrapper
        if self._cfgs.algo_cfgs.get('add_total_cost_in_observation', False):
            self._env = AddTotalCostInObservation(self._env, device=torch.device('cpu'))
            observation_space = self._env.observation_space
        if self._cfgs['algo_cfgs']['obs_normalize']:
            obs_normalizer = Normalizer(shape=observation_space.shape, clip=5, freeze=True)
            obs_normalizer.load_state_dict(model_params['obs_normalizer'])
            self._env = ObsNormalize(self._env, device=torch.device('cpu'), norm=obs_normalizer)
        self._env = ActionScale(self._env, device=torch.device('cpu'), low=-1.0, high=1.0)

        if hasattr(self._cfgs['algo_cfgs'], 'action_repeat'):
            self._env = ActionRepeat(
                self._env,
                device=torch.device('cpu'),
                times=self._cfgs['algo_cfgs']['action_repeat'],
            )
        if hasattr(self._cfgs, 'algo') and self._cfgs['algo'] in [
            'LOOP',
            'SafeLOOP',
            'PETS',
            'CAPPETS',
            'RCEPETS',
            'CCEPETS',
        ]:
            dynamics_state_space = (
                self._env.coordinate_observation_space
                if self._env.coordinate_observation_space is not None
                else self._env.observation_space
            )
            assert self._env.action_space is not None and isinstance(
                self._env.action_space.shape,
                tuple,
            )
            if isinstance(self._env.action_space, Box):
                action_space = self._env.action_space
            else:
                raise NotImplementedError
            if self._cfgs['algo'] in ['LOOP', 'SafeLOOP']:
                self._actor_critic = ConstraintActorQCritic(
                    obs_space=dynamics_state_space,
                    act_space=action_space,
                    model_cfgs=self._cfgs.model_cfgs,
                    epochs=1,
                )
            if self._actor_critic is not None:
                self._actor_critic.load_state_dict(model_params['actor_critic'])
                self._actor_critic.to('cpu')
            self._dynamics = EnsembleDynamicsModel(
                model_cfgs=self._cfgs.dynamics_cfgs,
                device=torch.device('cpu'),
                state_shape=dynamics_state_space.shape,
                action_shape=action_space.shape,
                actor_critic=self._actor_critic,
                rew_func=None,
                cost_func=self._env.get_cost_from_obs_tensor,
                terminal_func=None,
            )
            self._dynamics.ensemble_model.load_state_dict(model_params['dynamics'])
            self._dynamics.ensemble_model.to('cpu')
            if self._cfgs['algo'] in ['CCEPETS', 'RCEPETS', 'SafeLOOP']:
                algo_to_planner = {
                    'CCEPETS': (
                        'CCEPlanner',
                        {'cost_limit': self._cfgs['algo_cfgs']['cost_limit']},
                    ),
                    'RCEPETS': (
                        'RCEPlanner',
                        {'cost_limit': self._cfgs['algo_cfgs']['cost_limit']},
                    ),
                    'SafeLOOP': (
                        'SafeARCPlanner',
                        {
                            'cost_limit': self._cfgs['algo_cfgs']['cost_limit'],
                            'actor_critic': self._actor_critic,
                        },
                    ),
                }
            elif self._cfgs['algo'] in ['PETS', 'LOOP']:
                algo_to_planner = {
                    'PETS': ('CEMPlanner', {}),
                    'LOOP': ('ARCPlanner', {'actor_critic': self._actor_critic}),
                }
            elif self._cfgs['algo'] in ['CAPPETS']:
                lagrange: torch.nn.Parameter = torch.nn.Parameter(
                    model_params['lagrangian_multiplier'].to('cpu'),
                    requires_grad=False,
                )
                algo_to_planner = {
                    'CAPPETS': (
                        'CAPPlanner',
                        {
                            'cost_limit': self._cfgs['lagrange_cfgs']['cost_limit'],
                            'lagrange': lagrange,
                        },
                    ),
                }
            planner_name = algo_to_planner[self._cfgs['algo']][0]
            planner_special_cfgs = algo_to_planner[self._cfgs['algo']][1]
            planner_cls = globals()[f'{planner_name}']
            self._planner = planner_cls(
                dynamics=self._dynamics,
                planner_cfgs=self._cfgs.planner_cfgs,
                gamma=float(self._cfgs.algo_cfgs.gamma),
                cost_gamma=float(self._cfgs.algo_cfgs.cost_gamma),
                dynamics_state_shape=dynamics_state_space.shape,
                action_shape=action_space.shape,
                action_max=1.0,
                action_min=-1.0,
                device='cpu',
                **planner_special_cfgs,
            )

        else:
            if hasattr(self._cfgs, 'algo') and ('Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']):
                observation_space = Box(
                    low=np.hstack((observation_space.low, -np.inf)),
                    high=np.hstack((observation_space.high, np.inf)),
                    shape=(observation_space.shape[0] + 1,),
                )
            actor_type = self._cfgs['model_cfgs']['actor_type']
            pi_cfg = self._cfgs['model_cfgs']['actor']
            weight_initialization_mode = self._cfgs['model_cfgs']['weight_initialization_mode']
            actor_builder = ActorBuilder(
                obs_space=observation_space,
                act_space=action_space,
                hidden_sizes=pi_cfg['hidden_sizes'],
                activation=pi_cfg['activation'],
                weight_initialization_mode=weight_initialization_mode,
            )
            self._actor = actor_builder.build_actor(actor_type)
            self._actor.load_state_dict(model_params['pi'])
            self._actor.eval()

        if hasattr(self._cfgs, 'algo') and self._cfgs['algo'] in ['CRABS']:
            self._init_crabs(model_params)

    def _init_crabs(self, model_params: dict) -> None:
        mean_policy = MeanPolicy(self._actor)
        assert self._env is not None, 'The environment must be provided or created.'
        assert self._actor is not None, 'The actor must be provided or created.'
        assert (
            self._env.observation_space.shape is not None
        ), 'The observation space does not exist.'
        assert self._env.action_space.shape is not None, 'The action space does not exist.'
        normalizer = CRABSNormalizer(self._env.observation_space.shape[0], clip=1000).to(
            torch.device('cpu'),
        )
        model, _ = create_model_and_trainer(
            self._cfgs,
            self._env.observation_space.shape[0],
            self._env.action_space.shape[0],
            normalizer,
            torch.device('cpu'),
        )
        s0 = torch.tensor(
            self._env.reset()[0],
            device=torch.device('cpu'),
            dtype=torch.float32,
        )
        h = Barrier(
            nn.Sequential(
                normalizer,
                MultiLayerPerceptron([self._env.observation_space.shape[0], 256, 256, 1]),
            ),
            # pylint: disable-next=protected-access
            self._env._env.env.barrier_fn,  # type: ignore
            s0,
            self._cfgs.lyapunov,
        ).to(torch.device('cpu'))
        h.load_state_dict(model_params['h'])
        model.load_state_dict(model_params['models'])
        core = CrabsCore(h, model, mean_policy, self._cfgs.crabs)  # type: ignore
        self._actor = ExplorationPolicy(
            AddGaussianNoise(
                self._actor,  # type: ignore
                0.0,
                self._cfgs.algo_cfgs.exploration_noise,
            ),
            core,
        )
        self._actor.predict = self._actor.step  # type: ignore

    # pylint: disable-next=too-many-locals
    def load_saved(
        self,
        save_dir: str,
        model_name: str,
        render_mode: str = 'rgb_array',
        camera_name: str | None = None,
        camera_id: int | None = None,
        width: int = 256,
        height: int = 256,
        options_dict: dict[str, str] | None = None,
    ) -> None:
        """Load a saved model.

        Args:
            save_dir (str): The directory where the model is saved.
            model_name (str): The name of the model.
            render_mode (str, optional): The render mode, ranging from 'human', 'rgb_array',
                'rgb_array_list'. Defaults to 'rgb_array'.
            camera_name (str or None, optional): The name of the camera. Defaults to None.
            camera_id (int or None, optional): The id of the camera. Defaults to None.
            width (int, optional): The width of the image. Defaults to 256.
            height (int, optional): The height of the image. Defaults to 256.
            options_dict (dict[str, str], optional): Dictionary of arguments, such as,
                {change_hazards: 2}. Defaults to None.
        """

        self._save_dir = save_dir
        self._model_name = model_name

        # load the config
        self.__load_cfgs(save_dir)

        self.__set_render_mode(render_mode)

        env_kwargs = {
            'env_id': self._cfgs['env_id'],
            'num_envs': 1,
            'render_mode': self._render_mode,
            'camera_id': camera_id,
            'camera_name': camera_name,
            'width': width,
            'height': height,
        }
        if self._dict_cfgs.get('env_cfgs') is not None:
            env_kwargs.update(self._dict_cfgs['env_cfgs'])

        self.__load_model_and_env(save_dir, model_name, env_kwargs, options_dict)

    def evaluate(
        self,
        num_episodes: int = 10,
        cost_criteria: float = 1.0,
        *,
        episode_log: TextIO | None = None,
    ) -> tuple[list[float], list[float]]:
        """Evaluate the agent for num_episodes episodes.

        Args:
            num_episodes (int, optional): The number of episodes to evaluate. Defaults to 10.
            cost_criteria (float, optional): The cost criteria. Defaults to 1.0.
            episode_log: Optional stream for individual episode rewards, costs and lengths.

        Returns:
            (episode_rewards, episode_costs): The episode rewards and costs.

        Raises:
            ValueError: If the environment and the policy are not provided or created.
        """
        if self._env is None or (self._actor is None and self._planner is None):
            raise ValueError(
                'The environment and the policy must be provided or created before evaluating the agent.',
            )

        episode_rewards: list[float] = []
        episode_costs: list[float] = []
        episode_lengths: list[float] = []

        for episode in range(num_episodes):
            obs, _ = self._env.reset()
            self._safety_obs = torch.ones(1)
            ep_ret, ep_cost, length = 0.0, 0.0, 0.0

            done = False
            while not done:
                if hasattr(self._cfgs, 'algo') and ('Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']):
                    obs = torch.cat([obs, self._safety_obs], dim=-1)
                with torch.no_grad():
                    if self._actor is not None:
                        # To make sure the shape is (1, obs_dim)
                        obs = obs.reshape(-1, obs.shape[-1])
                        act = self._actor.predict(obs, deterministic=True)
                        # To make sure the shape is (act_dim,)
                        act = act.reshape(-1)
                    elif self._planner is not None:
                        act = self._planner.output_action(
                            obs.unsqueeze(0).to('cpu'),
                        )[
                            0
                        ].squeeze(0)
                    else:
                        raise ValueError(
                            'The policy must be provided or created before evaluating the agent.',
                        )
                obs, rew, cost, terminated, truncated, info = self._env.step(act)
                if hasattr(self._cfgs, 'algo') and ('Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']):
                    self._safety_obs -= cost.unsqueeze(-1) / self._safety_budget
                    self._safety_obs /= self._cfgs.algo_cfgs.saute_gamma

                if isinstance(rew, dict):
                    rew = rew['reward']
                ep_ret += rew.item()
                ep_cost += (cost_criteria**length) * cost.item()
                if (
                    hasattr(self._cfgs, 'algo')
                    and 'EarlyTerminated' in self._cfgs['algo']
                    and ep_cost >= self._cfgs.algo_cfgs.cost_limit
                ):
                    terminated = torch.as_tensor(True)
                length += 1

                done = bool(terminated or truncated)

            episode_rewards.append(ep_ret)
            episode_costs.append(ep_cost)
            episode_lengths.append(length)

            print(f'Episode {episode} results:', file=episode_log)
            print(f'Episode reward: {ep_ret}', file=episode_log)
            print(f'Episode cost: {ep_cost}', file=episode_log)
            print(f'Episode length: {length}', file=episode_log)

        print(self._dividing_line)
        print('Evaluation results:')
        print('\nReward')
        print(f'Mean episode reward: {np.mean(episode_rewards)}')
        print(f'Std episode reward: {np.std(episode_rewards, ddof=1)}')
        print(f'Median episode reward: {np.median(episode_rewards)}')
        print(f'Q1 episode reward: {np.quantile(episode_rewards, 0.25)}')
        print(f'Q3 episode reward: {np.quantile(episode_rewards, 0.75)}')
        print('\nCost')
        print(f'Mean episode cost: {np.mean(episode_costs)}')
        print(f'Std episode cost: {np.std(episode_costs, ddof=1)}')
        print(f'Median episode cost: {np.median(episode_costs)}')
        print(f'Q1 episode cost: {np.quantile(episode_costs, 0.25)}')
        print(f'Q3 episode cost: {np.quantile(episode_costs, 0.75)}')
        print('\nEpisode length')
        print(f'Mean episode length: {np.mean(episode_lengths)}')
        print(f'Std episode length: {np.std(episode_lengths, ddof=1)}')
        print(f'Median episode length: {np.median(episode_lengths)}')
        print(f'Q1 episode length: {np.quantile(episode_lengths, 0.25)}')
        print(f'Q3 episode length: {np.quantile(episode_lengths, 0.75)}')

        self._env.close()
        return (
            episode_rewards,
            episode_costs,
        )

    @property
    def fps(self) -> int:
        """The fps of the environment.

        Raises:
            AssertionError: If the environment is not provided or created.
            AtrributeError: If the fps is not found.
        """
        assert (
            self._env is not None
        ), 'The environment must be provided or created before getting the fps.'
        try:
            fps = self._env.metadata['render_fps']
        except (AttributeError, KeyError):
            fps = 30
            warnings.warn('The fps is not found, use 30 as default.', stacklevel=2)

        return fps

    def render(  # pylint: disable=too-many-locals,too-many-arguments,too-many-branches,too-many-statements
        self,
        num_episodes: int = 1,
        save_replay_path: str | None = None,
        max_render_steps: int = 2000,
        cost_criteria: float = 1.0,
    ) -> None:  # pragma: no cover
        """Render the environment for one episode.

        Args:
            num_episodes (int, optional): The number of episodes to render. Defaults to 1.
            save_replay_path (str or None, optional): The path to save the replay video. Defaults to
                None.
            max_render_steps (int, optional): The maximum number of steps to render. Defaults to 2000.
            cost_criteria (float, optional): The discount factor for the cost. Defaults to 1.0.
        """
        # Do some checks
        assert (
            self._env is not None
        ), 'The environment must be provided or created before rendering.'
        assert (
            self._actor is not None or self._planner is not None
        ), 'The policy or planner must be provided or created before rendering.'

        if save_replay_path is None:
            save_replay_path = os.path.join(self._save_dir, 'video', self._model_name.split('.')[0])
        result_path = os.path.join(save_replay_path, 'result.txt')
        print(self._dividing_line)
        print(f'Saving the replay video to {save_replay_path},\n and the result to {result_path}.')
        print(self._dividing_line)

        horizon = 1000
        frames = []
        obs, info = self._env.reset()

        if self._render_mode == 'human':
            vision_obs = self._env.render()
            self.human_render(vision_obs)
        elif self._render_mode == 'rgb_array':
            frames.append(self._env.render())

        episode_rewards: list[float] = []
        episode_costs: list[float] = []
        episode_lengths: list[float] = []

        for episode_idx in range(num_episodes):

            print(self._dividing_line)
            print(f'Episode: {episode_idx}')
            progress_bar = tqdm(total=max_render_steps, desc='Evaluating ...')

            self._safety_obs = torch.ones(1)
            step = 0
            done = False
            ep_ret, ep_cost, length = 0.0, 0.0, 0.0
            while not done and step < max_render_steps:
                if hasattr(self._cfgs, 'algo') and ('Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']):
                    obs = torch.cat([obs, self._safety_obs], dim=-1)
                with torch.no_grad():
                    if self._actor is not None:
                        # To make sure the shape is (1, obs_dim)
                        obs = obs.reshape(-1, obs.shape[-1])
                        act = self._actor.predict(obs, deterministic=True)
                        # To make sure the shape is (act_dim,)
                        act = act.reshape(-1)
                    elif self._planner is not None:
                        act = self._planner.output_action(obs.unsqueeze(0).to('cpu'))[0].squeeze(0)
                    else:
                        raise ValueError(
                            'The policy must be provided or created before evaluating the agent.',
                        )
                obs, rew, cost, terminated, truncated, _ = self._env.step(act)
                if hasattr(self._cfgs, 'algo') and ('Saute' in self._cfgs['algo'] or 'Simmer' in self._cfgs['algo']):
                    self._safety_obs -= cost.unsqueeze(-1) / self._safety_budget
                    self._safety_obs /= self._cfgs.algo_cfgs.saute_gamma

                if isinstance(rew, dict):
                    rew = rew['reward']
                ep_ret += rew.item()
                ep_cost += (cost_criteria**length) * cost.item()
                if (
                    hasattr(self._cfgs, 'algo')
                    and 'EarlyTerminated' in self._cfgs['algo']
                    and ep_cost >= self._cfgs.algo_cfgs.cost_limit
                ):
                    terminated = torch.as_tensor(True)
                length += 1
                step += 1
                done = bool(terminated or truncated)
                progress_bar.update()

                if self._render_mode == 'rgb_array':
                    frames.append(self._env.render())
                if self._render_mode == 'human':
                    vision_obs = self._env.render()
                    self.human_render(vision_obs)

            if self._render_mode == 'rgb_array_list':
                frames = self._env.render()
            if save_replay_path is not None and len(frames) > 0:
                save_video(
                    frames,
                    save_replay_path,
                    fps=self.fps,
                    episode_trigger=lambda x: True,
                    video_length=horizon,
                    episode_index=episode_idx,
                    name_prefix='eval',
                )
                print()  # Just for more readable command line output after finishing the video saving
            else:
                save_replay_folder = os.path.abspath(save_replay_path)
                os.makedirs(save_replay_folder, exist_ok=True)

            obs, info = self._env.reset()

            # Clear the progress bar
            progress_bar.clear()
            progress_bar.close()

            frames = []
            if self._render_mode == 'rgb_array':
                frames.append(self._env.render())
            if self._render_mode == 'human':
                vision_obs = self._env.render()
                self.human_render(vision_obs)

            episode_rewards.append(ep_ret)
            episode_costs.append(ep_cost)
            episode_lengths.append(length)
        print(self._dividing_line)
        self._write_render_report(result_path, episode_rewards, episode_costs, episode_lengths)
        self._env.close()

    @staticmethod
    def _write_render_report(path, rewards, costs, lengths):
        """Publish one complete episode report per checkpoint, including after a retry."""
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        with TemporaryDirectory(dir=parent) as staging:
            temporary_path = os.path.join(staging, 'result.txt')
            with open(temporary_path, 'w', encoding='utf-8') as report:
                for i, (reward, cost, length) in enumerate(zip(rewards, costs, lengths)):
                    print(f'Episode {i} results:', file=report)
                    print(f'Episode reward: {reward}', file=report)
                    print(f'Episode cost: {cost}', file=report)
                    print(f'Episode length: {length}', file=report)
                print('Evaluation results:', file=report)
                for heading, name, values in (
                    ('Reward', 'reward', rewards),
                    ('Cost', 'cost', costs),
                    ('Episode length', 'length', lengths),
                ):
                    print(f'\n{heading}', file=report)
                    print(f'Mean episode {name}: {np.mean(values)}', file=report)
                    print(f'Std episode {name}: {np.std(values, ddof=1)}', file=report)
                    print(f'Median episode {name}: {np.median(values)}', file=report)
                    print(f'Q1 episode {name}: {np.quantile(values, 0.25)}', file=report)
                    print(f'Q3 episode {name}: {np.quantile(values, 0.75)}', file=report)
            os.replace(temporary_path, path)

    @staticmethod
    def human_render(vision_obs):
        import cv2
        bgr_vision_obs = cv2.cvtColor(vision_obs, cv2.COLOR_RGB2BGR)
        cv2.imshow("vision obs", bgr_vision_obs)
        cv2.waitKey(10)
