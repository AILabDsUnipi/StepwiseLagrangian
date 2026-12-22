"""Regression checks for stepwise policies, their targets and scalar baselines."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from gymnasium.spaces import Box

from omnisafe import Agent
from omnisafe.algorithms import ALGORITHM2TYPE, SWPPOLag, SWTRPOLag, registry
from omnisafe.common.buffer import OnPolicyBuffer
from omnisafe.common.lagrange import LagrangeNetwork
from omnisafe.common.rdc import NN_LOSSES, SURROGATE_LOSSES, remaining_discounted_cost, validate_losses
from omnisafe.utils.config import Config, get_default_kwargs_yaml

ENV = 'SafetyHalfCheetahVelocity-v1'
PREFIX = 'cost_advantage_with_advantage_based_target_w_inf_horizon_rdc_'
MODES = ('expected', 'pessimistic', 'optimistic')


@pytest.mark.parametrize('name', ['PPOLag', 'TRPOLag', 'SACLag', 'DDPGLag'])
def test_scalar_baselines(name):
    cfg = get_default_kwargs_yaml(name, ENV, ALGORITHM2TYPE[name])
    assert 'add_total_cost_in_observation' not in cfg.algo_cfgs
    assert 'lagrange_multiplier' not in cfg.model_cfgs
    assert set(cfg.lagrange_cfgs) == {
        'cost_limit', 'lagrangian_multiplier_init', 'lambda_lr', 'lambda_optimizer',
    }


@pytest.mark.parametrize('name', ['TRPOLag', 'SW-TRPOLag'])
def test_trust_region_settings(name):
    cfg = get_default_kwargs_yaml(name, ENV, ALGORITHM2TYPE[name])
    assert {'cg_iters', 'cg_damping', 'fvp_sample_freq'} <= cfg.algo_cfgs.keys()
    assert {'clip', 'kl_early_stop', 'entropy_coef'}.isdisjoint(cfg.algo_cfgs)
    assert 'lr' not in cfg.model_cfgs.actor and 'linear_lr_decay' not in cfg.model_cfgs


def test_loss_choices():
    assert set(NN_LOSSES) == {'default', *(PREFIX + mode for mode in MODES)}
    variants = {
        PREFIX + mode + suffix
        for mode, suffix in product(MODES, ('', '_normalized', '_corrected_normalized'))
        if mode != 'expected' or suffix
    }
    assert set(SURROGATE_LOSSES) == {'default', *variants}
    for nn_loss, surrogate_loss in product(NN_LOSSES, SURROGATE_LOSSES):
        validate_losses(nn_loss, surrogate_loss, 0.99)
    with pytest.raises(ValueError, match='surrogate_loss'):
        validate_losses('default', PREFIX + 'expected', 0.99)
    with pytest.raises(ValueError, match='nn_loss'):
        validate_losses(PREFIX + 'expected_normalized', 'default', 0.99)
    with pytest.raises(ValueError, match='cost_gamma'):
        validate_losses('default', PREFIX + 'optimistic_corrected_normalized', 1.0)


@pytest.mark.parametrize('mode,final', [('expected', 7.0), ('optimistic', 8.0), ('pessimistic', 6.0)])
def test_budget_and_bootstrapped_advantage_target(mode, final):
    # At t=2, four units have been spent. With gamma=.5 their present
    # value at the start of the episode is 3, 2 or 4 depending on the mode.
    space = Box(-1.0, 1.0, shape=(1,))
    buf = OnPolicyBuffer(
        space, space, size=3, gamma=0.9, cost_gamma=0.5, lam=0.95, lam_c=1.0,
        advantage_estimator='gae',
    )
    buf.configure_rdc(10.0, mode)
    for t, spent in enumerate((0.0, 1.0, 4.0)):
        buf.store(timestep=t, total_cost=spent, value_c=1.0)
    buf.finish_path(last_value_c=torch.tensor([2.0]))
    data = buf.get()
    torch.testing.assert_close(data['rdc'], torch.tensor([10.0, 9.0, final]))
    a2 = 0.5 * final + 0.5 * 2.0 - 1.0
    a1 = 4.5 + 0.5 - 1.0 + 0.5 * a2
    a0 = 5.0 + 0.5 - 1.0 + 0.5 * a1
    torch.testing.assert_close(data['adv_c_target'], torch.tensor([a0, a1, a2]))
    unit = remaining_discounted_cost(10, 1.0, data['timestep'], data['total_cost'], mode)
    torch.testing.assert_close(unit, torch.tensor([10.0, 9.0, 6.0]))


@pytest.mark.parametrize('surrogate', SURROGATE_LOSSES)
def test_stepwise_actor_objective(surrogate):
    # A different multiplier at the next state exposes mistakes in weighted room.
    model = object.__new__(SWPPOLag)
    model.cost_gamma = 0.5
    model._target_mode = None
    model._policy_mode = SURROGATE_LOSSES[surrogate]
    model._cfgs = Config(lagrange_cfgs={'surrogate_loss': surrogate, 'cost_limit': 10.0})
    model._lagrange = lambda obs, act: obs
    model._actor_critic = SimpleNamespace(
        actor=SimpleNamespace(predict=lambda obs, deterministic: obs),
        cost_critic=lambda obs: [torch.tensor([2.0, 4.0])],
    )
    model._logger = SimpleNamespace(store=lambda values: None)
    data = {
        'obs': torch.tensor([[2.0], [1.0]]),
        'act': torch.zeros(2, 1),
        'next_obs': torch.tensor([[1.0], [3.0]]),
        'adv_r': torch.tensor([3.0, 5.0]),
        'adv_c': torch.tensor([1.0, 2.0]),
        'timestep': torch.tensor([0.0, 2.0]),
        'total_cost': torch.tensor([0.0, 4.0]),
    }
    lam = torch.tensor([2.0, 1.0])
    reward, cost = data['adv_r'], data['adv_c']
    expected = reward - lam * cost
    if model._policy_mode:
        room = torch.tensor([10.0, {'expected': 7.0, 'pessimistic': 6.0, 'optimistic': 8.0}[model._policy_mode]])
        if surrogate.endswith('_normalized'):
            centered = cost - (room - torch.tensor([1.0, 2.0]))
            expected = reward - lam * (centered - centered.mean())
            if surrogate.endswith('_corrected_normalized'):
                expected = expected * 2
        else:
            expected += lam * room - torch.tensor([1.0, 6.0])
    torch.testing.assert_close(model._stepwise_advantage(data), expected / (1 + lam))


@pytest.mark.parametrize('name,cls', [('SW-PPOLag', SWPPOLag), ('SW-TRPOLag', SWTRPOLag)])
def test_stepwise_training_and_checkpoint(tmp_path, name, cls):
    assert registry.get(name) is cls
    assert ALGORITHM2TYPE[name] == 'on-policy'
    agent = Agent(
        name, ENV,
        custom_cfgs={
            'train_cfgs': {'total_steps': 16},
            'env_cfgs': {'max_episode_steps': 4},
            'algo_cfgs': {'steps_per_epoch': 16, 'batch_size': 8, 'update_iters': 1},
            'logger_cfgs': {'log_dir': str(tmp_path), 'use_tensorboard': False},
            'lagrange_cfgs': {'lambda_batch_size': 8, 'lambda_update_iters': 1},
        },
    )
    model = agent.agent
    assert isinstance(model._lagrange, LagrangeNetwork)
    assert model._env.observation_space.shape[0] == model.base_env.observation_space.shape[0] + 1
    width = model._env.observation_space.shape[0] + model._env.action_space.shape[0]
    assert model._lagrange.lagrangian_multiplier[0].in_features == width
    before = [p.detach().clone() for p in model._lagrange.parameters()]
    agent.learn()
    assert any(not torch.equal(p, q) for p, q in zip(before, model._lagrange.parameters()))
    folder = Path(model.logger.log_dir) / 'torch_save'
    checkpoint = torch.load(next(folder.glob('*.pt')), map_location='cpu', weights_only=True)
    assert {'pi', 'lagrange', 'obs_normalizer'} <= checkpoint.keys()
    for key, tensor in model._lagrange.state_dict().items():
        torch.testing.assert_close(checkpoint['lagrange'][key], tensor)
