# Stepwise Lagrangian Policy Optimization with Safety Constraints

Official implementation of **SW-PPOLag** and **SW-TRPOLag**, built on [OmniSafe](https://github.com/PKU-Alignment/omnisafe).

| Policy update | Stepwise multiplier | Scalar multiplier |
| --- | --- | --- |
| PPO | [SW-PPOLag](omnisafe/omnisafe/configs/on-policy/SW-PPOLag.yaml) | [PPOLag](omnisafe/omnisafe/configs/on-policy/PPOLag.yaml) |
| TRPO | [SW-TRPOLag](omnisafe/omnisafe/configs/on-policy/SW-TRPOLag.yaml) | [TRPOLag](omnisafe/omnisafe/configs/on-policy/TRPOLag.yaml) |

## Installation

Start in the repository root with a fresh Python 3.10 environment. The training and rendering examples were tested with PyTorch 2.6.0 on CPU and Safety-Gymnasium 0.4.1.

```bash
python -m pip install -e ./omnisafe
cd omnisafe
```

Run the remaining commands from this directory. On headless Linux machines with EGL support, set `export MUJOCO_GL=egl` before rendering.

## Train

RESPO and RESPO-soft train for **9 million steps** per environment (300 epochs of 30,000 steps). The other 15 algorithms train for **10 million steps** per environment. Both stepwise algorithms use 500 epochs of 20,000 steps.

Each command trains one policy with seed `0`, plots the learning curves and renders **100 validation episodes** with seed `2024`. The default for `--val_episodes` is `100`.

```bash
python examples/train_from_yaml.py --algo SW-PPOLag --env-id SafetyPointGoal1-v0 --val_episodes 100
python examples/train_from_yaml.py --algo SW-TRPOLag --env-id SafetyPointGoal1-v0 --val_episodes 100
```

Use `--algo` and `--env-id` to select a configuration. OmniSafe loads the algorithm defaults and applies the matching environment settings. Each run saves its resolved `config.json`, training history in `progress.csv` and final checkpoint in `torch_save/` under `runs/`.

<details>
<summary>The 15 baselines and five environments in the paper</summary>

| Group | Identifiers |
| --- | --- |
| [On-policy baselines](omnisafe/omnisafe/configs/on-policy) | `PPOLag`, `TRPOLag`, `CPO`, `PCPO`, `FOCOPS`, `RCPO`, `P3O`, `CUP`, `PPOSaute`, `PPOSimmerPID`, `RESPO`, `RESPO-soft` |
| [Off-policy baselines](omnisafe/omnisafe/configs/off-policy) | `SACLag`, `DDPGLag`, `FAC` |
| Navigation | `SafetyPointGoal1-v0`, `SafetyRacecarCircle2-v0` |
| Velocity | `SafetyHalfCheetahVelocity-v1`, `SafetyAntVelocity-v1`, `SafetyHumanoidVelocity-v1` |

For the RESPO-soft ablation, set `add_total_cost_in_observation: True` under `algo_cfgs` in [RESPO-soft.yaml](omnisafe/omnisafe/configs/on-policy/RESPO-soft.yaml). This appends the accumulated episode cost to each observation before normalization. The default is `False`.

</details>

### Stepwise settings

SW-PPOLag and SW-TRPOLag append the accumulated episode cost to the observation. The multiplier network takes the resulting observation and the action as inputs. The episode cost limit is **25**.

Appendix G varies four settings by environment. The table gives the cost discount (`cost_gamma`), cost GAE parameter (`lam_c`), multiplier learning rate (`lambda_lr`) and RDC mode.

| Environment | SW-PPOLag γ<sub>c</sub> / λ<sub>c</sub> | λ learning rate | RDC | SW-TRPOLag γ<sub>c</sub> / λ<sub>c</sub> | λ learning rate | RDC |
| --- | --- | --- | --- | --- | --- | --- |
| `SafetyPointGoal1-v0` | 0.998 / 0.99 | 3e-5 | Pessimistic | 0.998 / 0.99 | 3e-4 | Pessimistic |
| `SafetyRacecarCircle2-v0` | 0.99 / 0.95 | 3e-5 | Expected | 0.99 / 0.95 | 3e-6 | Expected |
| `SafetyHalfCheetahVelocity-v1` | 0.99 / 0.95 | 3e-8 | Pessimistic | 0.95 / 0.998 | 5e-6 | Optimistic |
| `SafetyAntVelocity-v1` | 0.998 / 0.95 | 3e-4 | Optimistic | 0.95 / 0.998 | 3e-4 | Pessimistic |
| `SafetyHumanoidVelocity-v1` | 0.998 / 0.9 | 3e-4 | Pessimistic | 0.9 / 0.998 | 3e-7 | Expected |

### Run multiple experiments

The [experiment grid](omnisafe/omnisafe/configs/exp_grid/experiment_grid.yaml) runs SW-PPOLag on PointGoal1 with training seeds `[0, 1, 2, 3, 4]`. Each final policy is evaluated on 100 episodes, giving **500 episodes per algorithm and environment**. Change `algo` and `env_id` to select other experiments. Leave `hyperparams` empty to keep the environment-specific settings.

```bash
python examples/run_experiment_grid.py
```

## Evaluate

Set `log_dir` in [policy_evaluation.yaml](omnisafe/omnisafe/configs/evaluation/policy_evaluation.yaml) to the run directory containing `config.json`. The evaluator saves videos and statistics for 100 episodes per checkpoint.

```bash
python examples/evaluate_saved_policy.py
```

### Render the stepwise multiplier and remaining discounted cost

Use an **SW-PPOLag** checkpoint and the `config.json` saved with it. Replace the run directory below with your own. The final checkpoint for PointGoal1 is `epoch-500.pt`.

```bash
run='runs/SW-PPOLag-{SafetyPointGoal1-v0}/REPLACE_WITH_RUN'
python scripts/render_env-lambda-rdc_swppolag.py \
  "$run/torch_save/epoch-500.pt" "$run/config.json" "$run/frames"
```

The [renderer](omnisafe/scripts/render_env-lambda-rdc_swppolag.py) writes one PNG per step for ten episodes, starting at `frames/episode_01/step_0000.png`. Each frame shows the state before the action, the accumulated cost, the learned multiplier λ and three estimates of remaining discounted cost (RDC). The expected estimate spreads past costs evenly, the pessimistic estimate places them first, and the optimistic estimate places them last. Use a fresh output directory for each run.

## Plot

After evaluation, set `log_dirs` and `legends` in the corresponding configuration.

| Comparison | Configuration | Command |
| --- | --- | --- |
| Individual runs | [Run directories](omnisafe/omnisafe/configs/plots/many_single_experiments.yml) | `python examples/plot_many_single_experiments.py` |
| Multiple seeds per algorithm | [Parent directories](omnisafe/omnisafe/configs/plots/many_multiple_experiments.yml) | `python examples/plot_many_multiple_experiments.py` |

## License

This repository includes modified OmniSafe code and is distributed under the [Apache License 2.0](LICENSE).
