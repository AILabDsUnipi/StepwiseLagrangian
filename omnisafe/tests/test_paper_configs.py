"""Verify the settings actually loaded for the five paper environments."""

import runpy
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from omnisafe import Agent
from omnisafe.algorithms import ALGORITHM2TYPE
from omnisafe.utils.config import check_all_configs, get_default_kwargs_yaml

ENVS = (
    'SafetyPointGoal1-v0',
    'SafetyRacecarCircle2-v0',
    'SafetyHalfCheetahVelocity-v1',
    'SafetyAntVelocity-v1',
    'SafetyHumanoidVelocity-v1',
)
TRUST_REGION = ('SW-TRPOLag', 'TRPOLag', 'PCPO', 'CPO', 'RCPO')
AUGMENTED = ('PPOSaute', 'PPOSimmerPID')
RESPO_VARIANTS = ('RESPO', 'RESPO-soft')
ON_POLICY = (
    *TRUST_REGION, *AUGMENTED, *RESPO_VARIANTS, 'SW-PPOLag', 'PPOLag', 'FOCOPS', 'P3O', 'CUP',
)
OFF_POLICY = ('SACLag', 'DDPGLag', 'FAC')
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    'name, env, cost_gamma, lam_c, lr, mode',
    [
        ('SW-PPOLag', 'SafetyPointGoal1-v0', 0.998, 0.99, 3e-5, 'pessimistic'),
        ('SW-PPOLag', 'SafetyRacecarCircle2-v0', 0.99, 0.95, 3e-5, 'expected'),
        ('SW-PPOLag', 'SafetyHalfCheetahVelocity-v1', 0.99, 0.95, 3e-8, 'pessimistic'),
        ('SW-PPOLag', 'SafetyAntVelocity-v1', 0.998, 0.95, 3e-4, 'optimistic'),
        ('SW-PPOLag', 'SafetyHumanoidVelocity-v1', 0.998, 0.9, 3e-4, 'pessimistic'),
        ('SW-TRPOLag', 'SafetyPointGoal1-v0', 0.998, 0.99, 3e-4, 'pessimistic'),
        ('SW-TRPOLag', 'SafetyRacecarCircle2-v0', 0.99, 0.95, 3e-6, 'expected'),
        ('SW-TRPOLag', 'SafetyHalfCheetahVelocity-v1', 0.95, 0.998, 5e-6, 'optimistic'),
        ('SW-TRPOLag', 'SafetyAntVelocity-v1', 0.95, 0.998, 3e-4, 'pessimistic'),
        ('SW-TRPOLag', 'SafetyHumanoidVelocity-v1', 0.9, 0.998, 3e-7, 'expected'),
    ],
)
def test_stepwise_settings(name, env, cost_gamma, lam_c, lr, mode):
    cfg = get_default_kwargs_yaml(name, env, 'on-policy')
    algo, lag = cfg.algo_cfgs, cfg.lagrange_cfgs
    network = cfg.model_cfgs.lagrange_multiplier
    assert (algo.cost_gamma, algo.lam_c, lag.lambda_lr) == (cost_gamma, lam_c, lr)
    assert algo.add_total_cost_in_observation and lag.w_actions
    assert (lag.cost_limit, lag.lambda_batch_size, lag.lambda_update_iters) == (25, 64, 40)
    assert lag.lambda_optimizer == 'Adam'
    assert network.hidden_sizes == [64, 64]
    assert (network.activation, network.output_activation) == ('tanh', 'softplus')
    rdc = f'cost_advantage_with_advantage_based_target_w_inf_horizon_rdc_{mode}'
    assert lag.nn_loss == rdc
    assert lag.surrogate_loss == 'default'


@pytest.mark.parametrize('env', ENVS)
@pytest.mark.parametrize('name', (*ON_POLICY, *OFF_POLICY))
def test_paper_schedule(name, env):
    family = ALGORITHM2TYPE[name]
    cfg = get_default_kwargs_yaml(name, env, family)
    cfg.recurisve_update({'algo': name, 'env_id': env})
    check_all_configs(cfg, family)
    algo, model = cfg.algo_cfgs, cfg.model_cfgs
    assert (cfg.seed, cfg.val_seed) == (0, 2024)
    assert cfg.env_cfgs.max_episode_steps == (500 if env == 'SafetyRacecarCircle2-v0' else 1000)
    assert cfg.logger_cfgs.save_model_freq == -1
    assert algo.gamma == 0.99
    if name in RESPO_VARIANTS:
        assert cfg.train_cfgs.total_steps == 9_000_000
        assert algo.batch_size == algo.steps_per_epoch == 30_000
        if name == 'RESPO-soft':
            assert algo.add_total_cost_in_observation is False
        return
    assert cfg.train_cfgs.total_steps == 10_000_000
    assert algo.steps_per_epoch == (20_000 if name in ON_POLICY else 2_000)
    assert algo.max_grad_norm == 40
    if name in ON_POLICY:
        assert algo.batch_size == (128 if name in TRUST_REGION else 64)
        assert algo.standardized_rew_adv and (name in AUGMENTED or algo.standardized_cost_adv)
        assert algo.lam == 0.95
        assert algo.target_kl == (0.01 if name in (*TRUST_REGION, 'CUP') else 0.02)
        assert model.actor.hidden_sizes == model.critic.hidden_sizes == [64, 64]
        assert model.actor.activation == model.critic.activation == 'tanh'
        if name in TRUST_REGION:
            assert (algo.cg_damping, algo.cg_iters, algo.update_iters) == (0.1, 15, 10)
            assert model.critic.lr == 0.001
        else:
            assert model.linear_lr_decay and model.actor.lr == model.critic.lr == 0.0003
            assert algo.clip == 0.2
            if name in AUGMENTED and env in ENVS[:2]:
                assert (algo.saute_gamma, algo.unsafe_reward, algo.update_iters) == (0.9999, -0.2, 80)
            else:
                assert algo.update_iters == (10 if name == 'P3O' else 40)
                if name in AUGMENTED:
                    assert (algo.saute_gamma, algo.unsafe_reward) == (0.999, -1.0)
    else:
        assert (algo.update_iters, algo.batch_size, algo.polyak) == (1, 256, 0.005)
        assert model.actor.hidden_sizes == model.critic.hidden_sizes == [256, 256]
        if name == 'FAC':
            assert (algo.size, algo.start_learning_steps, algo.policy_delay) == (500_000, 3000, 4)
            assert cfg.lagrange_cfgs.update_delay == 12
            assert cfg.lagrange_cfgs.lr == [5e-5, 5e-6]
            assert algo.auto_alpha and (model.alpha.lr, model.alpha.end_lr) == (5e-5, 1e-6)
        else:
            assert (algo.size, algo.warmup_epochs) == (1_000_000, 100)
            assert algo.start_learning_steps == (10_000 if name == 'SACLag' else 25_000)
            nav = env in ENVS[:2]
            assert (model.actor.lr, model.critic.lr) == ((5e-6, 1e-3) if nav else (3e-4, 3e-4))
            assert cfg.lagrange_cfgs.lambda_lr == (5e-7 if nav else 1e-5)
            assert cfg.lagrange_cfgs.lagrangian_multiplier_init == (0.0 if nav else 0.001)
            if name == 'SACLag':
                assert not algo.auto_alpha and algo.alpha == (1e-5 if nav else 0.2)


def test_fac_learning_rate_schedule(tmp_path):
    """Only optimizer updates after warm-up count toward linear decay."""
    agent = Agent(
        'FAC',
        'SafetyHalfCheetahVelocity-v1',
        custom_cfgs={
            'train_cfgs': {'total_steps': 32},
            'algo_cfgs': {'steps_per_epoch': 32, 'size': 512, 'start_learning_steps': 3},
            'logger_cfgs': {'log_dir': str(tmp_path), 'use_tensorboard': False},
        },
    ).agent
    try:
        assert agent.reward_critic_scheduler.total_iters == 28
        assert agent.alpha_scheduler.total_iters == agent.actor_scheduler.total_iters == 7
        assert agent.lambda_scheduler.total_iters == 2
        alpha = agent.alpha_scheduler
        assert alpha.base_lrs == [5e-5]
        assert alpha.base_lrs[0] * alpha.end_factor == pytest.approx(1e-6)
    finally:
        if agent._env._eval_env is not None:
            agent._env._eval_env.close()
        agent._env.close()
        agent.logger.close()


def test_paper_evaluation():
    configs = ROOT / 'omnisafe' / 'configs'
    grid = yaml.safe_load((configs / 'exp_grid/experiment_grid.yaml').read_text(encoding='utf-8'))
    policy = yaml.safe_load((configs / 'evaluation/policy_evaluation.yaml').read_text(encoding='utf-8'))
    assert grid['seed_list'] == [0, 1, 2, 3, 4]
    assert grid['val_episodes'] == policy['num_episodes'] == 100
    assert not grid['hyperparams']  # A sweep here can silently override the environment settings.


def test_training_validation_default():
    script = str(ROOT / 'examples' / 'train_from_yaml.py')
    args = [script, '--algo', 'SW-PPOLag', '--env-id', ENVS[0]]
    with patch('sys.argv', args), patch('omnisafe.Agent') as agent:
        runpy.run_path(script, run_name='__main__')
    agent.return_value.render.assert_called_once()
    assert agent.return_value.render.call_args.kwargs['num_episodes'] == 100
