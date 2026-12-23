"""Episode budgets and the gated RESPO-soft objective."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from omnisafe import Agent
from omnisafe.algorithms import ALGORITHM2TYPE, RESPOSoft, registry
from omnisafe.utils.config import get_default_kwargs_yaml


def budget_agent(steps, budget=25.0, gamma=0.5):
    agent = object.__new__(RESPOSoft)
    agent._cfgs = get_default_kwargs_yaml('RESPO-soft', 'SafetyHalfCheetahVelocity-v1', 'on-policy')
    agent._cfgs.lagrange_cfgs.cost_limit = budget
    agent._cfgs.algo_cfgs.gamma = gamma
    agent._cfgs.algo_cfgs.lam_c = 1.0
    agent._cfgs.algo_cfgs.standardized_cost_adv = False
    agent._steps_per_epoch = steps
    agent._unfinished_episodes = {}
    agent.ref = lambda obs: obs[..., :1]
    agent.overrun_critic = lambda obs: obs[..., 1:2]
    agent.raw_soft_penalty = nn.Parameter(torch.tensor(0.0))
    agent.raw_penalty = nn.Parameter(torch.tensor(0.0))
    agent.penalty_optimizer = torch.optim.SGD([agent.raw_soft_penalty, agent.raw_penalty], lr=1.0)
    agent._logger = Mock()
    return agent


def rollout(risks, before, costs, timesteps):
    risks = torch.tensor(risks, dtype=torch.float32)
    obs = torch.stack((risks, torch.zeros_like(risks)), dim=-1)
    return {
        'obs': obs,
        'next_obs': torch.zeros_like(obs),
        'total_cost': torch.tensor(before, dtype=torch.float32),
        'cost': torch.tensor(costs, dtype=torch.float32),
        'timestep': torch.tensor(timesteps, dtype=torch.float32),
    }


@pytest.mark.parametrize(
    ('gamma', 'first_hard', 'soft_dual'),
    [
        (0.5, 2.5, -13 / 12),
        (1.0, 4.0, -0.5),
    ],
)
def test_multiplier_updates_average_soft_over_episodes_and_hard_over_steps(
    gamma, first_hard, soft_dual
):
    agent = budget_agent(6, gamma=gamma)
    data = rollout(
        [0.25, 0.9, 0.75, 0.1, 0.0, 0.0],
        [0, 18, 0, 26, 0, 20],
        [18, 7, 26, 3, 20, 1],
        [0, 1, 0, 1, 0, 1],
    )
    paths = [(slice(0, 2), False, True), (slice(2, 4), True, True), (slice(4, 6), True, True)]
    agent._prepare_rollout(data, paths)
    torch.testing.assert_close(data['state_risk'], torch.tensor([0.25, 0.9, 0.75, 0.1, 0.0, 0.0]))
    torch.testing.assert_close(data['ref_target'], torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0]))
    # Only the second episode breaches the budget. Its newly incurred overrun costs are 1 and 3.
    torch.testing.assert_close(
        data['overrun_target'], torch.tensor([0.0, 0.0, first_hard, 3.0, 0.0, 0.0])
    )
    torch.testing.assert_close(data['adv_overrun'], data['overrun_target'])
    # Three episodes contribute to the soft mean and six transitions to the hard mean.
    torch.testing.assert_close(agent.raw_soft_penalty, torch.tensor(soft_dual))
    hard_dual = 0.5 * (0.25 * first_hard + 0.9 * 3.0) / 6
    torch.testing.assert_close(agent.raw_penalty, torch.tensor(hard_dual))
    assert not agent._unfinished_episodes


def test_rollout_cut_preserves_soft_episode_start_and_updates_hard_on_each_rollout():
    agent = budget_agent(2, budget=4.0)
    agent._cfgs.algo_cfgs.ref_discount = 0.8
    data = rollout([0.1, 0.2, 0.6, 0.7], [0, 1, 0, 3], [1, 1, 3, 3], [0, 1, 0, 1])
    data['next_obs'][1] = torch.tensor([0.3, 0.8])
    data['next_obs'][3] = torch.tensor([0.4, 0.5])
    cuts = [(slice(0, 2), False, False), (slice(2, 4), False, False)]
    agent._prepare_rollout(data, cuts)
    # The first segment ends within budget with a bootstrap of 0.3. The second crosses at step 1.
    torch.testing.assert_close(data['ref_target'], torch.tensor([0.192, 0.24, 0.8, 1.0]))
    torch.testing.assert_close(data['overrun_target'], torch.tensor([0.2, 0.4, 1.125, 2.25]))
    assert agent.raw_soft_penalty.item() == 0
    # The bootstrapped returns are paired with the four current predictions.
    first_hard_update = torch.tensor(0.203125)
    torch.testing.assert_close(agent.raw_penalty, first_hard_update)

    final = rollout([0.9, 0.9, 0.8, 0.8], [2, 3, 6, 7], [1, 1, 1, 2], [2, 3, 2, 3])
    final['next_obs'][:, 0] = 0.9  # Both episodes end, so neither uses this prediction.
    agent._prepare_rollout(final, [(slice(0, 2), False, True), (slice(2, 4), True, True)])
    torch.testing.assert_close(final['state_risk'], torch.tensor([0.9, 0.9, 0.8, 0.8]))
    torch.testing.assert_close(final['ref_target'], torch.tensor([0.0, 0.0, 1.0, 1.0]))
    torch.testing.assert_close(final['overrun_target'], torch.tensor([0.0, 0.0, 2.0, 2.0]))
    # Soft returns are 1.875 and 5. The hard mean for this rollout is (0.2*2 + 0.2*2)/4.
    torch.testing.assert_close(agent.raw_soft_penalty, torch.tensor(-0.378125))
    torch.testing.assert_close(
        agent.raw_penalty, first_hard_update + first_hard_update.sigmoid() * 0.2
    )
    assert not agent._unfinished_episodes


def test_adam_only_advances_soft_multiplier_on_episode_completion():
    agent = budget_agent(3, budget=1.0, gamma=1.0)
    agent.penalty_optimizer = torch.optim.Adam([agent.raw_soft_penalty, agent.raw_penalty], lr=0.1)
    mixed = rollout([0.5, 0.75, 0.25], [0, 0, 1], [3, 1, 1], [0, 0, 1])
    mixed['next_obs'][-1, 1] = 2.0
    agent._prepare_rollout(mixed, [(slice(0, 1), True, True), (slice(1, 3), False, False)])
    # One completed episode gives a soft residual of 1. The three weighted hard targets are 1, 0.75 and 2.25.
    torch.testing.assert_close(agent.raw_soft_penalty.grad, torch.tensor(-0.5))
    torch.testing.assert_close(agent.raw_penalty.grad, torch.tensor(-2 / 3))
    previous_soft = agent.raw_soft_penalty.detach().clone()

    cut = rollout([1.0, 0.5, 0.0], [2, 3, 3], [1, 0, 0], [2, 3, 4])
    cut['next_obs'][-1, 1] = 1.0
    agent._prepare_rollout(cut, [(slice(0, 3), False, False)])
    assert agent.raw_soft_penalty.grad is None
    torch.testing.assert_close(agent.raw_soft_penalty, previous_soft, atol=0, rtol=0)
    assert agent.penalty_optimizer.state[agent.raw_soft_penalty]['step'] == 1
    assert agent.penalty_optimizer.state[agent.raw_penalty]['step'] == 2


def test_zero_budget_matches_discounted_step_cost_returns_and_gae_at_a_cut():
    agent = budget_agent(3, budget=0.0)
    agent._cfgs.algo_cfgs.lam_c = 0.75
    data = rollout([0.1, 0.2, 0.3], [0, 1, 3], [1, 2, 3], [0, 1, 2])
    data['obs'][:, 1] = torch.tensor([0.2, 0.9, 0.4])
    data['next_obs'][-1, 1] = 0.6
    agent._prepare_rollout(data, [(slice(0, 3), False, False)])
    torch.testing.assert_close(data['overrun_target'], torch.tensor([2.825, 3.65, 3.3]))
    torch.testing.assert_close(data['adv_overrun'], torch.tensor([2.1453125, 2.3875, 2.9]))
    hard_mean = (0.9 * 2.825 + 0.8 * 3.65 + 0.7 * 3.3) / 3
    torch.testing.assert_close(agent.raw_penalty, torch.tensor(0.5 * hard_mean))


@pytest.mark.parametrize('ref_discount', [0.0, 0.99, 1.0])
def test_discounted_soft_budget_can_be_met_while_raw_episode_breaches_25(ref_discount):
    agent = budget_agent(26, gamma=0.99)
    agent._cfgs.algo_cfgs.ref_discount = ref_discount
    data = rollout([0.0] * 26, range(26), [1.0] * 26, range(26))
    agent._prepare_rollout(data, [(slice(0, 26), False, True)])
    torch.testing.assert_close(data['ref_target'], ref_discount ** torch.arange(25, -1, -1))
    torch.testing.assert_close(data['overrun_target'], 0.99 ** torch.arange(25, -1, -1))
    soft_return = sum(0.99**t for t in range(26))
    torch.testing.assert_close(agent.raw_soft_penalty, torch.tensor((soft_return - 25) / 2))
    mean_hard_return = sum(0.99 ** (25 - t) for t in range(26)) / 26
    torch.testing.assert_close(agent.raw_penalty, torch.tensor(mean_hard_return / 2))


def test_lingering_over_budget_preserves_breach_without_charging_the_same_excess_again():
    agent = budget_agent(4, gamma=0.5)
    data = rollout([0.0] * 4, [0, 24, 27, 28], [24, 3, 1, 0], range(4))
    agent._prepare_rollout(data, [(slice(0, 4), True, True)])
    # Raw totals 24, 27, 28, 28 produce hard step costs 0, 2, 1, 0.
    torch.testing.assert_close(data['overrun_target'], torch.tensor([1.25, 2.5, 1.0, 0.0]))
    torch.testing.assert_close(data['ref_target'], torch.tensor([0.99, 1.0, 1.0, 1.0]))


def test_actor_weights_each_transition_by_its_own_risk_in_a_shuffled_minibatch():
    agent = budget_agent(4)
    q = torch.tensor([0.1, 0.8, 0.0, 1.0])
    data = rollout(q.tolist(), [0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 2, 3])
    agent._prepare_rollout(data, [(slice(0, 4), True, True)])
    reward = torch.full((4,), 4.0, requires_grad=True)
    soft = torch.full((4,), 2.0, requires_grad=True)
    hard = torch.full((4,), 3.0, requires_grad=True)
    data.update(adv_c=soft, adv_overrun=hard, soft_penalty=2.0, hard_penalty=3.0)
    ids = torch.tensor([2, 0, 3, 1])
    ratio = torch.ones(4)
    loss = agent._actor_loss(reward[ids], ratio, ratio, data, ids)
    torch.testing.assert_close(loss, torch.tensor(6.15))
    loss.backward()
    torch.testing.assert_close(reward.grad, -(1 - q) / 4)
    torch.testing.assert_close(soft.grad, 2 * (1 - q) / 4)
    torch.testing.assert_close(hard.grad, (3 * (1 - q) + q) / 4)


def test_reachability_fit_learns_budget_outcomes_and_next_rollout_uses_new_weights():
    agent = budget_agent(2)
    agent.ref = nn.Sequential(nn.Linear(2, 1, bias=False), nn.Sigmoid())
    nn.init.zeros_(agent.ref[0].weight)
    agent.ref_optimizer = torch.optim.Adam(agent.ref.parameters(), lr=agent._cfgs.algo_cfgs.ref_lr)
    agent.overrun_critic = nn.Linear(2, 1)
    agent.overrun_optimizer = torch.optim.Adam(agent.overrun_critic.parameters())
    data = rollout([-1, 1], [0, 0], [25, 26], [0, 0])
    paths = [(slice(0, 1), True, True), (slice(1, 2), True, True)]
    agent._prepare_rollout(data, paths)
    torch.testing.assert_close(data['ref_target'], torch.tensor([0.0, 1.0]))
    assert not data['state_risk'].requires_grad

    agent._fit_extra(data['obs'], data, torch.arange(2))
    fitted = agent.ref(data['obs']).detach().squeeze(-1)
    assert fitted[0] < 0.5 < fitted[1]
    torch.testing.assert_close(data['state_risk'], torch.full((2,), 0.5))
    next_rollout = rollout([-1, 1], [0, 0], [25, 26], [0, 0])
    agent._prepare_rollout(next_rollout, paths)
    torch.testing.assert_close(next_rollout['state_risk'], fitted)


@pytest.mark.parametrize('add_total_cost', [False, True])
def test_episode_spans_ppo_updates_with_optional_cost_observation(tmp_path, add_total_cost):
    assert registry.get('RESPO-soft') is RESPOSoft
    assert ALGORITHM2TYPE['RESPO-soft'] == 'on-policy'
    cfg = get_default_kwargs_yaml('RESPO-soft', 'SafetyHalfCheetahVelocity-v1', 'on-policy')
    assert cfg.lagrange_cfgs.cost_limit == 25 and cfg.val_seed == 2024
    assert cfg.algo_cfgs.ref_discount == 0.99
    agent = Agent(
        'RESPO-soft',
        'SafetyHalfCheetahVelocity-v1',
        custom_cfgs={
            'train_cfgs': {'total_steps': 12},
            'algo_cfgs': {
                'steps_per_epoch': 6,
                'batch_size': 6,
                'update_iters': 1,
                'add_total_cost_in_observation': add_total_cost,
            },
            'env_cfgs': {'max_episode_steps': 4},
            'logger_cfgs': {
                'log_dir': str(tmp_path),
                'use_tensorboard': False,
                'save_model_freq': 1,
            },
        },
    ).agent
    try:
        checkpoint = Path(agent.logger.log_dir) / 'torch_save' / 'epoch-0.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert {
            'pi',
            'reward_critic',
            'cost_critic',
            'reachability',
            'overrun_critic',
            'raw_penalty',
            'raw_soft_penalty',
        } <= saved.keys()
        base_dim = agent.base_env.observation_space.shape[0]
        assert agent._env.observation_space.shape[0] == base_dim + int(add_total_cost)
        for expected in ([0, 1, 2, 3, 0, 1], [2, 3, 0, 1, 2, 3]):
            agent._env.rollout(6, agent._actor_critic, agent._buf, agent.logger)
            data = agent._buf.get()
            torch.testing.assert_close(data['timestep'], torch.tensor(expected).float())
            if add_total_cost:
                torch.testing.assert_close(data['obs'][:, -1], data['total_cost'])
                torch.testing.assert_close(
                    data['next_obs'][:, -1], data['total_cost'] + data['cost']
                )
            for segment, _, complete in agent._buf.paths:
                if complete:
                    cost = data['cost'][segment]
                    torch.testing.assert_close(
                        data['target_value_c'][segment],
                        torch.stack(
                            [
                                (
                                    cost[i:] * cfg.algo_cfgs.gamma ** torch.arange(len(cost) - i)
                                ).sum()
                                for i in range(len(cost))
                            ]
                        ),
                    )
            agent._prepare_rollout(data, agent._buf.paths)
            agent._buf.paths.clear()
        assert not agent._unfinished_episodes
    finally:
        if agent._env._eval_env is not None:
            agent._env._eval_env.close()
        agent._env.close()
        agent.logger.close()
