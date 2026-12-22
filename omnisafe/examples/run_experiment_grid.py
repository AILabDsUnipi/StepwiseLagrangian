"""Run multiple train processes based on the provided hyperparameters."""

import argparse

import yaml

from omnisafe.common.experiment_grid import ExperimentGrid
from omnisafe.utils.exp_grid_tools import train


def run_experiment_grid(cfg: dict) -> None:

    # Build the grid
    eg = ExperimentGrid(exp_name=cfg["exp_name"])
    eg.add("env_id", cfg["env_id"])
    eg.add("algo", cfg["algo"])

    # Iterate over hyperparams and add them to the grid.
    for key, values in cfg["hyperparams"].items():
        if not isinstance(values, (list, tuple)):
            values = [values]
        eg.add(key, list(values))

    # Seeds
    eg.add("seed", list(cfg["seed_list"]))

    # check: total runs divisible by num_pool
    total = 1
    total *= len(cfg["env_id"])
    total *= len(cfg["algo"])
    total *= len(cfg["seed_list"])
    for v in cfg.get("hyperparams", {}).values():
        total *= len(v if isinstance(v, (list, tuple)) else [v])
    num_pool = int(cfg["num_pool"])
    if total % num_pool != 0:
        print(f"WARNING: total runs ({total}) not divisible by num_pool ({num_pool}).")

    # Train, then evaluate the saved policies.
    eg.run(train, num_pool=num_pool)
    episodes = int(cfg["val_episodes"])
    if cfg.get("record_video", True):
        eg.render(num_episodes=episodes, render_mode="rgb_array", width=256, height=256)
    else:
        eg.evaluate(num_episodes=episodes, save_results=True)


if __name__ == '__main__':

    # Read yml file
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='./omnisafe/configs/exp_grid/experiment_grid.yaml')
    with open(parser.parse_args().config, encoding='utf-8') as yml_file:
        config = yaml.safe_load(yml_file)

    # Run the experiments
    run_experiment_grid(config)
