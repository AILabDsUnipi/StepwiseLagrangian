# Stepwise Lagrangian Policy Optimization with Safety Constraints

Official implementation of **SW-PPOLag** and **SW-TRPOLag**, built on [OmniSafe](https://github.com/PKU-Alignment/omnisafe). Both algorithms learn a Lagrange multiplier at each step from the current observation and, optionally, the action.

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

Choose an algorithm with `--algo`. Each command loads its own YAML configuration, trains the policy, plots the learning curves and renders one validation episode.

```bash
python examples/train_from_yaml.py --algo SW-PPOLag --env-id SafetyPointGoal1-v0 --val_episodes 1
python examples/train_from_yaml.py --algo SW-TRPOLag --env-id SafetyPointGoal1-v0 --val_episodes 1
```

The defaults are short example runs. Adjust `train_cfgs.total_steps` and `algo_cfgs.steps_per_epoch` in the linked YAML files for longer experiments. Each run creates a directory under `runs/` with `config.json`, `progress.csv` and checkpoints in `torch_save/`.

<details>
<summary>More algorithms and example environments</summary>

- [On-policy baselines](omnisafe/omnisafe/configs/on-policy) include `PPO`, `PPOLag`, `TRPOLag`, `CPO`, `PCPO`, `FOCOPS`, `RCPO`, `P3O`, `CUP`, `PPOSaute`, `PPOSimmerPID`, `RESPO`, `RESPO-soft` and `RCO`.
- [Off-policy baselines](omnisafe/omnisafe/configs/off-policy) include `SAC`, `DDPG`, `SACLag`, `DDPGLag`, `FAC` and `RCRL`.
- Navigation tasks include `SafetyPointGoal1-v0`, `SafetyCarButton1-v0`, `SafetyCarButton2-v0`, `SafetyPointPush1-v0`, `SafetyDoggoPush1-v0` and `SafetyRacecarCircle2-v0`.
- Velocity tasks include `SafetyHalfCheetahVelocity-v1`, `SafetyHumanoidVelocity-v1` and `SafetyAntVelocity-v1`.

</details>

### Stepwise settings

Both stepwise configurations append the accumulated episode cost to the observation by default. Set `lagrange_cfgs.w_actions` to `False` to condition the multiplier on the observation alone.

| Setting in `lagrange_cfgs` | What it controls | Default |
| --- | --- | --- |
| `cost_limit` | Episode cost budget | `25.0` |
| `nn_loss` | Target for the multiplier network | Expected remaining discounted cost |
| `surrogate_loss` | Cost term in the policy update | Expected, corrected and normalized |

The YAML files list the exact accepted loss names. Select `default` for `nn_loss` to use the mean episode cost, or for `surrogate_loss` to omit the remaining-budget correction.

### Run multiple experiments

Set the algorithms, environments, seeds and hyperparameters in [experiment_grid.yaml](omnisafe/omnisafe/configs/exp_grid/experiment_grid.yaml).

```bash
python examples/run_experiment_grid.py
```

## Evaluate

Set `log_dir` in [policy_evaluation.yaml](omnisafe/omnisafe/configs/evaluation/policy_evaluation.yaml) to the run directory containing `config.json`. The evaluator saves videos and episode statistics for each checkpoint.

```bash
python examples/evaluate_saved_policy.py
```

### Render the stepwise multiplier and remaining discounted cost

Use an **SW-PPOLag** checkpoint and the `config.json` saved with it. Replace the run directory below with your own. The default example saves `epoch-5.pt`.

```bash
run='runs/SW-PPOLag-{SafetyPointGoal1-v0}/REPLACE_WITH_RUN'
python scripts/render_env-lambda-rdc_swppolag.py \
  "$run/torch_save/epoch-5.pt" "$run/config.json" "$run/frames"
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
