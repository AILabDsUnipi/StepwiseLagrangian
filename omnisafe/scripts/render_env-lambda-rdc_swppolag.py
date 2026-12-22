"""Render ten SW-PPOLag evaluation episodes as per-timestep PNG figures.

From the omnisafe directory:
    python scripts/render_env-lambda-rdc_swppolag.py MODEL.pt CONFIG.json OUTPUT_DIR

Use the resolved config saved with the checkpoint. Each image describes the state
*before* its action. PNG metadata retains the unrounded values used in the plot.
On headless Linux, use the same MuJoCo backend as for video evaluation (e.g. EGL).
"""

import argparse
import json
import math
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

EPISODES = 10
CPU = torch.device('cpu')


def load_config(path):
    from omnisafe.utils.config import Config

    text = path.read_text(encoding='utf-8')
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = yaml.safe_load(text)
    if not isinstance(data, dict) or not isinstance(data.get('env_id'), str):
        raise ValueError('Supply the resolved model config (normally config.json) with one env_id.')
    cfg = Config.dict2config(data)
    # Older SW-PPOLag runs saved the base algorithm name and a multiplier network.
    if cfg.get('algo') not in ('SW-PPOLag', 'PPOLag') or 'lagrange_multiplier' not in cfg.model_cfgs:
        raise ValueError('Expected a resolved SW-PPOLag run config with a multiplier network.')
    if not 0 <= cfg.algo_cfgs.cost_gamma <= 1 or not math.isfinite(cfg.lagrange_cfgs.cost_limit):
        raise ValueError('RDC requires a finite cost limit and a cost discount in [0, 1].')
    return cfg


def wrap_for_evaluation(env, cfg, weights):
    from omnisafe.common.normalizer import Normalizer
    from omnisafe.envs.wrapper import (
        ActionScale, AddTotalCostInObservation,
        CountTotalCost, ObsNormalize, TimeLimit,
    )

    # Same observation order, frozen statistics and action scaling as Evaluator.load_saved.
    if env.need_time_limit_wrapper:
        env = TimeLimit(env, time_limit=env.max_episode_steps, device=CPU)
    env = CountTotalCost(env, device=CPU)
    if cfg.algo_cfgs.get('add_total_cost_in_observation', False):
        env = AddTotalCostInObservation(env, device=CPU)
    if cfg.algo_cfgs.obs_normalize:
        norm = Normalizer(shape=env.observation_space.shape, clip=5, freeze=True)
        norm.load_state_dict(weights['obs_normalizer'])
        env = ObsNormalize(env, device=CPU, norm=norm)
    return ActionScale(env, device=CPU, low=-1.0, high=1.0)


def load_networks(env, cfg, weights):
    from omnisafe.common.lagrange import LagrangeNetwork
    from omnisafe.models.actor import ActorBuilder

    model = cfg.model_cfgs
    actor = ActorBuilder(
        obs_space=env.observation_space,
        act_space=env.action_space,
        hidden_sizes=model.actor.hidden_sizes,
        activation=model.actor.activation,
        weight_initialization_mode=model.weight_initialization_mode,
    ).build_actor(model.actor_type)
    multiplier = LagrangeNetwork(
        obs_space=env.observation_space,
        act_space=env.action_space,
        model_cfgs=model,
        w_actions=cfg.lagrange_cfgs.w_actions,
    )
    actor.load_state_dict(weights['pi'])
    multiplier.load_state_dict(weights['lagrange'])
    return actor.eval(), multiplier.eval()


def remaining_discounted_costs(budget, gamma, step, spent):
    """Use OnPolicyBuffer.finish_path's three assumptions about costs already incurred.

    Expected spreads the cumulative cost across past steps. Pessimistic places it
    at the earliest step and optimistic at the most recent one.
    """
    if step == 0:
        return budget, budget, budget
    # Mean of 1, gamma, ..., gamma**(step-1). Use the limit at gamma=1.
    mean_discount = 1.0 if gamma == 1 else (1.0 - gamma**step) / (step * (1.0 - gamma))
    expected = budget - mean_discount * spent
    pessimistic = budget - spent
    optimistic = budget - gamma ** (step - 1) * spent
    return expected, pessimistic, optimistic


# Colors and dash patterns both identify the estimates when curves overlap or are printed in gray.
RDC_STYLES = (
    ('Expected', '#007B78', '-', 'o'),
    ('Pessimistic', '#AC491D', '--', 's'),
    ('Optimistic', '#425DA3', ':', '^'),
)
INK = '#192B38'
MUTED = '#526675'
LAMBDA_COLOR = '#743B72'


def history_axes(fig, bounds, horizon):
    ax = fig.add_axes(bounds)
    ax.set_facecolor(fig.get_facecolor())
    ax.set_xlim(0, max(1, horizon - 1))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.margins(y=0.16)
    ax.grid(axis='y', color='#DEE5E8', linewidth=0.7)
    ax.spines[['left', 'right', 'top']].set_visible(False)
    ax.spines['bottom'].set_color('#AFBDC3')
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    return ax


class EpisodeFigure:
    """Reuse the same artists for an episode, retaining only scalar histories and one frame."""

    def __init__(self, frame, cfg, episode, horizon):
        fig = Figure(figsize=(11.6, 6.4), dpi=120, facecolor='#FAFBFA')
        self.canvas = FigureCanvasAgg(fig)
        fig.text(0.045, 0.94, 'SW-PPOLag', fontsize=23, weight='bold', color=INK)
        fig.text(0.045, 0.885, cfg.env_id, fontsize=13, color=MUTED)
        fig.text(0.955, 0.945, f'Episode {episode:02d} / {EPISODES}', ha='right',
                 fontsize=14, weight='bold', color=INK)
        self.step_label = fig.text(0.955, 0.887, '', ha='right', fontsize=12, color=MUTED)

        scene = fig.add_axes([0.045, 0.132, 0.407, 0.738])
        self.image = scene.imshow(frame, interpolation='antialiased')
        scene.set_axis_off()
        self.cost_label = fig.text(0.045, 0.076, '', fontsize=12, color=INK)
        fig.text(0.045, 0.036, f'Cost limit {cfg.lagrange_cfgs.cost_limit:g}     '
                 f'Cost discount {cfg.algo_cfgs.cost_gamma:g}', fontsize=10, color=MUTED)

        symbol = 'λ(sₜ, aₜ)' if cfg.lagrange_cfgs.w_actions else 'λ(sₜ)'
        fig.text(0.52, 0.795, f'Lagrange multiplier   {symbol}', fontsize=15, color=INK)
        self.lambda_label = fig.text(0.955, 0.795, '', ha='right', color=LAMBDA_COLOR,
                                     fontsize=20, weight='bold')
        self.lambda_ax = history_axes(fig, [0.555, 0.552, 0.397, 0.185], horizon)
        self.lambda_ax.tick_params(axis='x', labelbottom=False)
        self.lambda_line, = self.lambda_ax.plot([], [], color=LAMBDA_COLOR, lw=1.9,
                                                marker='o', markevery=[-1], ms=3.5)

        fig.text(0.52, 0.455, 'Remaining discounted cost', fontsize=16, weight='bold', color=INK)
        self.rdc_ax = history_axes(fig, [0.555, 0.132, 0.397, 0.16], horizon)
        self.rdc_ax.set_xlabel('Episode timestep', fontsize=10, color=MUTED)
        self.rdc_labels, self.rdc_lines = [], []
        for x, (name, color, style, marker) in zip((0.52, 0.673, 0.837), RDC_STYLES):
            swatch = Line2D([x, x + 0.011, x + 0.022], [0.395] * 3, transform=fig.transFigure,
                            color=color, ls=style, lw=1.8, marker=marker, markevery=[1], ms=3.5)
            fig.add_artist(swatch)
            fig.text(x + 0.029, 0.387, name, fontsize=11, weight='bold', color=color)
            self.rdc_labels.append(fig.text(x, 0.332, '', fontsize=17, color=INK))
            line, = self.rdc_ax.plot([], [], color=color, ls=style, lw=1.8,
                                     marker=marker, markevery=[-1], ms=3.5)
            self.rdc_lines.append(line)
        self.steps, self.lambdas = [], []
        self.rdc_history = [[], [], []]
        self.context = dict(env_id=cfg.env_id, episode=episode, cost_limit=cfg.lagrange_cfgs.cost_limit,
                            cost_gamma=cfg.algo_cfgs.cost_gamma)

    def save(self, path, frame, step, spent, multiplier, rdcs):
        self.image.set_data(frame)
        self.step_label.set_text(f'Timestep {step}')
        self.cost_label.set_text(f'Accumulated cost  {spent:g}')
        self.lambda_label.set_text(f'{multiplier:.4g}')
        self.steps.append(step)
        self.lambdas.append(multiplier)
        self.lambda_line.set_data(self.steps, self.lambdas)
        for value, history, line, label in zip(rdcs, self.rdc_history, self.rdc_lines, self.rdc_labels):
            history.append(value)
            line.set_data(self.steps, history)
            label.set_text(f'{value:.3f}')
        for ax in (self.lambda_ax, self.rdc_ax):
            ax.relim()
            ax.autoscale_view(scalex=False)

        values = dict(self.context, timestep=step, accumulated_cost=spent, lagrange_multiplier=multiplier,
                      rdc_expected=rdcs[0], rdc_pessimistic=rdcs[1], rdc_optimistic=rdcs[2])
        self.canvas.print_png(path, metadata={'Description': json.dumps(values, allow_nan=False)},
                              pil_kwargs={'compress_level': 3})


@torch.inference_mode()
def render_episode(env, actor, multiplier, cfg, episode, horizon, directory):
    obs, info = env.reset()
    frame = env.render()
    figure = EpisodeFigure(frame, cfg, episode, horizon)
    step = 0
    while True:
        state = obs.reshape(1, -1)
        action = actor.predict(state, deterministic=True)
        # Forward includes the fitted network's output coefficient and optional action input.
        penalty = multiplier.predict(state, action).item()
        spent = float(info['total_cost'])
        rdcs = remaining_discounted_costs(cfg.lagrange_cfgs.cost_limit, cfg.algo_cfgs.cost_gamma,
                                          step, spent)
        figure.save(directory / f'step_{step:04d}.png', frame, step, spent, penalty, rdcs)
        obs, _, _, terminated, truncated, info = env.step(action.squeeze(0))
        step += 1
        if terminated or truncated:
            return step
        frame = env.render()


def render(checkpoint, config_path, output_dir):
    # Import OmniSafe after argument parsing, as its package initializer sets up the display.
    from omnisafe.envs import make

    cfg = load_config(config_path)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if 'pi' not in weights or 'lagrange' not in weights:
        raise ValueError('The checkpoint must contain both the saved policy (pi) and lambda network (lagrange).')
    torch.set_num_threads(cfg.train_cfgs.get('torch_threads', 1))
    options = dict(cfg.get('env_cfgs') or {})
    options.update(num_envs=1, device=CPU, render_mode='rgb_array')
    options.setdefault('width', 480)
    options.setdefault('height', 480)
    if options.get('camera_id') is None:
        options.setdefault('camera_name', 'track')

    output_dir.mkdir(parents=True, exist_ok=True)
    targets = [output_dir / f'episode_{ep:02d}' for ep in range(1, EPISODES + 1)]
    for target in targets:
        if target.exists():
            raise FileExistsError(f'{target} already exists. Choose a fresh output directory.')

    with closing(make(cfg.env_id, **options)) as raw_env, TemporaryDirectory(dir=output_dir) as staging:
        horizon = raw_env.max_episode_steps or cfg.env_cfgs.max_episode_steps
        env = wrap_for_evaluation(raw_env, cfg, weights)
        actor, multiplier = load_networks(env, cfg, weights)
        env.set_seed(cfg.val_seed)
        for episode, target in enumerate(targets, start=1):
            directory = Path(staging) / target.name
            directory.mkdir()
            count = render_episode(env, actor, multiplier, cfg, episode, horizon, directory)
            print(f'Episode {episode:02d}/{EPISODES}: {count} frames', flush=True)
        for target in targets:
            (Path(staging) / target.name).rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('checkpoint', type=Path, help='Trained SW-PPOLag .pt checkpoint')
    parser.add_argument('config', type=Path, help='Saved run config, usually config.json')
    parser.add_argument('output_dir', type=Path, help='Destination for the ten episode directories')
    args = parser.parse_args()
    render(args.checkpoint, args.config, args.output_dir)


if __name__ == '__main__':
    main()
