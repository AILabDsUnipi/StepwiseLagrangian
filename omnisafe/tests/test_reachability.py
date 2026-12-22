"""Regression tests for signed reachability, path boundaries and per-state policy weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from omnisafe import Agent
from omnisafe.evaluator import Evaluator
from omnisafe.algorithms.off_policy.rcrl import RCRL
from omnisafe.algorithms.on_policy.reachability.rco import RCO
from omnisafe.algorithms.on_policy.reachability.respo import RESPO
from omnisafe.common.reachability import (
    maximum_to_go,
    reachability_q_target,
    signed_violation,
    violation_to_go,
)
from omnisafe.utils.config import get_default_kwargs_yaml


@pytest.mark.parametrize(
    ('name', 'batch', 'epochs', 'kl'),
    [('RESPO', 30000, 300, 0.1), ('RESPO-soft', 30000, 300, 0.1), ('RCO', 8000, 1250, 0.01)],
)
def test_ppo_presets_use_full_rollouts(name, batch, epochs, kl):
    cfg = get_default_kwargs_yaml(name, 'SafetyHalfCheetahVelocity-v1', 'on-policy')
    assert cfg.algo_cfgs.batch_size == cfg.algo_cfgs.steps_per_epoch == batch
    assert cfg.train_cfgs.total_steps == epochs * batch
    assert cfg.algo_cfgs.target_kl == kl


@pytest.mark.parametrize('name', ['RESPO', 'RESPO-soft'])
def test_respo_uses_configured_gamma_for_reward_and_cost_returns_and_gae(tmp_path, name):
    preset = get_default_kwargs_yaml(name, 'SafetyHalfCheetahVelocity-v1', 'on-policy')
    assert preset.algo_cfgs.gamma == preset.algo_cfgs.cost_gamma == 0.99
    agent = Agent(
        name,
        'SafetyHalfCheetahVelocity-v1',
        custom_cfgs={
            'train_cfgs': {'total_steps': 3},
            'algo_cfgs': {
                'gamma': 0.5,
                'lam': 0.75,
                'lam_c': 0.75,
                'steps_per_epoch': 3,
                'batch_size': 3,
                'standardized_rew_adv': False,
                'standardized_cost_adv': False,
            },
            'logger_cfgs': {'log_dir': str(tmp_path), 'use_tensorboard': False},
        },
    ).agent
    try:
        assert agent._cfgs.algo_cfgs.cost_gamma == 0.5
        for value in (1.0, 2.0, 3.0):
            sample = torch.tensor([value])
            agent._buf.store(reward=sample, cost=sample)
        agent._buf.finish_path(terminated=True)
        data = agent._buf.get()
        for key in ('target_value_r', 'target_value_c'):
            torch.testing.assert_close(data[key], torch.tensor([2.75, 3.5, 3.0]))
        for key in ('adv_r', 'adv_c'):
            torch.testing.assert_close(data[key], torch.tensor([2.171875, 3.125, 3.0]))
        if name == 'RESPO':
            assert agent._cfgs.algo_cfgs.ref_discount == 0.99
    finally:
        if agent._env._eval_env is not None:
            agent._env._eval_env.close()
        agent._env.close()
        agent.logger.close()


def test_repeated_video_evaluation_publishes_only_the_latest_complete_report(tmp_path, monkeypatch):
    path = tmp_path / 'video' / 'result.txt'
    Evaluator._write_render_report(path, [100, 200], [0, 0], [8, 8])
    Evaluator._write_render_report(path, [2, 4], [25, 26], [8, 8])
    complete = path.read_text()
    assert complete.count('Episode 0 results:') == complete.count('Episode 1 results:') == 1
    assert 'Mean episode reward: 3.0' in complete
    assert 'Mean episode cost: 25.5' in complete
    assert 'Episode reward: 100' not in complete

    def fail_publish(*_):
        raise OSError('cannot publish report')

    monkeypatch.setattr('omnisafe.evaluator.os.replace', fail_publish)
    with pytest.raises(OSError):
        Evaluator._write_render_report(path, [9, 9], [0, 0], [3, 3])
    assert path.read_text() == complete


def test_rac_uses_published_optimizer_settings_and_the_study_episode_limit(tmp_path):
    agent = Agent(
        'RCRL',
        'SafetyHalfCheetahVelocity-v1',
        custom_cfgs={
            'train_cfgs': {'total_steps': 120},
            'algo_cfgs': {'steps_per_epoch': 60, 'start_learning_steps': 23},
            'logger_cfgs': {'log_dir': str(tmp_path), 'use_tensorboard': False},
        },
    ).agent
    training = agent._env
    evaluation = training._eval_env
    try:
        assert training.action_space.shape == (6,)
        assert agent._target_entropy == -2
        assert (agent._buf._max_size, agent._buf._batch_size) == (50000, 512)
        ac = agent._actor_critic
        optimizers = (
            ac.actor_optimizer,
            ac.reward_critic_optimizer,
            ac.cost_critic_optimizer,
            agent.lambda_optimizer,
            agent._alpha_optimizer,
        )
        for optimizer in optimizers:
            assert all(group['betas'] == (0.99, 0.999) for group in optimizer.param_groups)
            assert all(group['eps'] == 1e-7 for group in optimizer.param_groups)
        assert ac.actor.log_std_bounds == (-5.0, 1.0)
        for live, target in (
            (ac.actor, ac.target_actor),
            (ac.reward_critic, ac.target_reward_critic),
            (ac.cost_critic, ac.target_cost_critic),
        ):
            for actual, copy in zip(live.parameters(), target.parameters()):
                torch.testing.assert_close(actual, copy)
        for network in (ac.actor, ac.reward_critic, ac.cost_critic, agent.lambda_net):
            for layer in network.modules():
                if isinstance(layer, nn.Linear):
                    assert torch.count_nonzero(layer.bias) == 0
                    assert (
                        layer.weight.abs().max()
                        <= 2 * (2 / layer.in_features) ** 0.5 / 0.87962566 + 1e-6
                    )
        assert agent.reward_critic_scheduler.total_iters == 96
        assert agent.alpha_scheduler.total_iters == agent.actor_scheduler.total_iters == 24
        assert agent.lambda_scheduler.total_iters == 8
        alpha_schedule = agent.alpha_scheduler
        assert alpha_schedule.base_lrs[0] * alpha_schedule.end_factor == pytest.approx(8e-6)

        action = torch.zeros(1, *training.action_space.shape)
        horizon = 1000
        for env in (training, evaluation):
            env.reset()
            for step in range(1, horizon + 1):
                _, _, _, terminated, truncated, _ = env.step(action)
                if terminated.item() or truncated.item():
                    break
            assert step == horizon and truncated.item()
    finally:
        evaluation.close()
        training.close()
        agent.logger.close()


def test_rac_backup_preserves_safe_values_and_terminal_precedence():
    h = signed_violation(torch.tensor([0.0, 0.0, 1.0, 0.0]))
    next_q = torch.tensor([1.0, 1.0, -1.0, -0.5])
    done = torch.tensor([True, False, False, False])
    expected = torch.tensor([-1.0, 0.0, 1.0, -0.75])
    torch.testing.assert_close(reachability_q_target(h, done, next_q, 0.5), expected)


def test_rac_critic_targets_share_one_action_and_bootstrap_reward_at_termination():
    agent = object.__new__(RCRL)
    agent._cfgs = SimpleNamespace(
        algo_cfgs=SimpleNamespace(gamma=0.5, cost_gamma=1.0, safety_scale=20)
    )
    agent._log_alpha = torch.zeros(1)
    action = torch.tensor([[0.2], [0.7]])
    obs = torch.zeros_like(action)
    ac = Mock()
    ac.actor.predict.return_value = action
    ac.actor.log_prob.return_value = torch.tensor([-1.0, -2.0])
    ac.target_reward_critic.return_value = (torch.tensor([2.0, 4.0]), torch.tensor([3.0, 1.0]))
    ac.target_cost_critic.return_value = (torch.tensor([5.0, 3.0]),)
    agent._actor_critic = ac
    reward, safety = agent._critic_targets(
        torch.ones(2), torch.zeros(2), torch.tensor([True, False]), obs
    )
    torch.testing.assert_close(reward, torch.tensor([2.5, 2.5]))
    torch.testing.assert_close(safety, torch.tensor([-20.0, 3.0]))
    ac.actor.predict.assert_called_once_with(obs, deterministic=False)
    ac.target_reward_critic.assert_called_once_with(obs, action)
    ac.target_cost_critic.assert_called_once_with(obs, action)


def test_rac_fits_each_reward_critic_with_half_mse_and_its_own_gradient_limit():
    agent = SimpleNamespace(
        _cfgs=SimpleNamespace(
            algo_cfgs=SimpleNamespace(
                use_critic_norm=False,
                max_grad_norm=3.0,
            )
        )
    )
    nets = nn.ModuleList(nn.Linear(1, 1, bias=False) for _ in range(2))
    with torch.no_grad():
        nets[0].weight.zero_()
        nets[1].weight.fill_(9.8)
    critic = Mock(side_effect=lambda obs, act: [net(obs).squeeze(-1) for net in nets])
    critic.net_lst = nets
    obs = torch.ones(2, 1)
    optimizer = torch.optim.SGD(nets.parameters(), lr=1.0)
    RCRL._fit_critic(agent, critic, optimizer, obs, obs, torch.full((2,), 10.0))
    torch.testing.assert_close(nets[0].weight, torch.tensor([[3.0]]))
    torch.testing.assert_close(nets[1].weight, torch.tensor([[10.0]]))


def test_path_maximum_and_discounted_first_violation():
    h = torch.tensor([-1.0, 1.0, -1.0, -1.0])
    torch.testing.assert_close(
        maximum_to_go(h, torch.tensor(-0.4)), torch.tensor([1.0, 1.0, -0.4, -0.4])
    )
    torch.testing.assert_close(
        violation_to_go(h, torch.tensor(0.8), 0.5), torch.tensor([0.5, 1.0, 0.2, 0.4])
    )


@pytest.mark.parametrize(('bootstrap', 'tail'), [('cost_indicator', 1.0), ('reachability', 0.5)])
def test_respo_bootstraps_each_cut_and_updates_penalty_only_with_completed_episodes(
    bootstrap, tail
):
    raw = nn.Parameter(torch.tensor(0.25))
    context = SimpleNamespace(
        _cfgs=SimpleNamespace(algo_cfgs=SimpleNamespace(ref_bootstrap=bootstrap, ref_discount=0.5)),
        ref=lambda obs: torch.full((*obs.shape[:-1], 1), 0.5),
        _actor_critic=SimpleNamespace(cost_critic=lambda obs: [torch.tensor(0.1)]),
        raw_penalty=raw,
        penalty_optimizer=torch.optim.SGD([raw], lr=0.1),
        _logger=SimpleNamespace(store=lambda *_: None),
    )
    data = {
        'obs': torch.ones(4, 1),
        'next_obs': torch.ones(4, 1),
        'cost': torch.tensor([1.0, 0.0, 0.0, 0.0]),
        'total_cost': torch.tensor([0.0, 1.0, 0.0, 0.0]),
    }
    RESPO._prepare_rollout(context, data, [(slice(0, 2), True, True), (slice(2, 4), False, False)])
    torch.testing.assert_close(
        data['ref_target'], torch.tensor([1.0, 0.0, 0.25 * tail, 0.5 * tail])
    )
    torch.testing.assert_close(raw, torch.tensor(0.30))
    RESPO._prepare_rollout(context, data, [(slice(0, 4), False, False)])
    torch.testing.assert_close(raw, torch.tensor(0.30))


def test_respo_suppresses_reward_in_unsafe_states_and_leaves_cost_ratio_unclipped():
    data = {
        'unsafe': torch.tensor([0.0, 1.0]),
        'penalty': torch.tensor(3.0),
        'adv_c': torch.tensor([1.0, 2.0]),
    }
    loss = RESPO._actor_loss(
        None,
        torch.tensor([2.0, 100.0]),
        torch.tensor([1.0, 2.0]),
        torch.ones(2),
        data,
        torch.arange(2),
    )
    torch.testing.assert_close(loss, torch.tensor(((3.0 - 2.0) + 4.0) / 8.0))


def test_respo_policy_initialization_and_sampled_kl(tmp_path):
    agent = Agent(
        'RESPO',
        'SafetyHalfCheetahVelocity-v1',
        custom_cfgs={'logger_cfgs': {'log_dir': str(tmp_path), 'use_tensorboard': False}},
    ).agent
    try:
        actor = agent._actor_critic.actor
        torch.testing.assert_close(actor.log_std, torch.full_like(actor.log_std, -0.5))
        obs = torch.zeros(2, *agent._env.observation_space.shape)
        old_policy = actor(obs)
        act = old_policy.mean.detach()
        logp = actor.log_prob(act).detach() + torch.tensor([0.3, -0.1])
        kl = agent._policy_kl(old_policy, actor, {'obs': obs, 'act': act, 'logp': logp})
        torch.testing.assert_close(kl, torch.tensor(0.1))
    finally:
        if agent._env._eval_env is not None:
            agent._env._eval_env.close()
        agent._env.close()
        agent.logger.close()


def test_rco_uses_per_state_multipliers_and_clips_the_cost_surrogate():
    data = {'adv_c': torch.tensor([1.0, -1.0]), 'multiplier': torch.tensor([2.0, 5.0])}
    loss = RCO._actor_loss(
        None,
        torch.zeros(2),
        torch.tensor([1.5, 1.5]),
        torch.tensor([1.2, 1.2]),
        data,
        torch.arange(2),
    )
    torch.testing.assert_close(loss, torch.tensor((2.0 * 1.5 - 5.0 * 1.2) / 2.0))


def test_rco_only_bootstraps_unfinished_rollouts():
    context = SimpleNamespace(
        _cfgs=SimpleNamespace(algo_cfgs=SimpleNamespace(cost_gamma=0.99, lam_c=0.95)),
        multiplier=nn.Identity(),
        _actor_critic=SimpleNamespace(cost_critic=Mock(return_value=[torch.tensor(0.75)])),
    )
    data = {
        'obs': torch.zeros(6, 1),
        'next_obs': torch.arange(6).float()[:, None],
        'cost': torch.zeros(6),
        'adv_c': torch.zeros(6),
        'value_c': torch.zeros(6),
        'target_value_c': torch.zeros(6),
    }
    RCO._prepare_rollout(
        context,
        data,
        [
            (slice(0, 2), False, True),
            (slice(2, 4), True, True),
            (slice(4, 6), False, False),
        ],
    )
    torch.testing.assert_close(
        data['target_value_c'], torch.tensor([-1.0, -1.0, -1.0, -1.0, 0.75, 0.75])
    )
    context._actor_critic.cost_critic.assert_called_once()


def test_rco_multiplier_ascends_the_post_update_policy_surrogate():
    multiplier = nn.Linear(2, 1, bias=False)
    nn.init.ones_(multiplier.weight)
    actor = Mock()
    logp = torch.full((2,), 1.5).log().requires_grad_()
    actor.log_prob.return_value = logp
    context = SimpleNamespace(
        multiplier=multiplier,
        _actor_critic=SimpleNamespace(actor=actor),
        dual_optimizer=torch.optim.SGD(multiplier.parameters(), lr=1.0),
        _cfgs=SimpleNamespace(algo_cfgs=SimpleNamespace(clip=0.2)),
        _logger=SimpleNamespace(store=lambda *_: None),
    )
    data = {
        'obs': torch.eye(2),
        'act': torch.zeros(2, 1),
        'logp': torch.zeros(2),
        'adv_c': torch.tensor([1.0, -2.0]),
        'target_value_c': torch.ones(2),
    }
    RCO._after_update(context, data)
    torch.testing.assert_close(multiplier.weight, torch.tensor([[1.75, -0.2]]))
    assert logp.grad is None


def test_rac_dual_uses_policy_actions_and_pairs_each_state_with_its_own_violation():
    multiplier = nn.Linear(2, 1, bias=False)
    nn.init.ones_(multiplier.weight)
    states = torch.eye(2)
    context = SimpleNamespace(
        _cfgs=SimpleNamespace(lagrange_cfgs=SimpleNamespace(cost_limit=0.0, max_grad_norm=3.0)),
        lambda_net=multiplier,
        lambda_optimizer=torch.optim.SGD(multiplier.parameters(), lr=1.0),
        _actor_critic=SimpleNamespace(
            actor=SimpleNamespace(predict=lambda obs, deterministic: torch.tensor([[-1.0], [1.0]])),
            cost_critic=lambda obs, act: [act.squeeze(-1)],
        ),
        _logger=SimpleNamespace(store=lambda *_: None),
    )
    RCRL._update_lagrange_multiplier(context, states, torch.zeros(2, 1))
    torch.testing.assert_close(multiplier.weight, torch.tensor([[0.5, 1.5]]))
