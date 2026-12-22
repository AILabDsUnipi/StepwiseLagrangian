"""Example of plotting training curves of many experiments."""
import yaml

from omnisafe.utils.plotter import Plotter
from omnisafe.common.statistics_tools import ManyExperimentStats


if __name__ == '__main__':

    # Read yml file
    yml_path = './omnisafe/configs/plots/many_single_experiments.yml'
    with open(yml_path, 'r') as yml_file:
        data = yaml.safe_load(yml_file)
    log_dirs = data['log_dirs']
    legends = data['legends']
    save_dir = data['save_dir']

    # Plots
    plotter = Plotter()
    plotter.make_plots(
        log_dirs,
        legends,
        'Steps',
        None,  # None means to plot everything
        False,
        smooth=1,
        save_dir=save_dir
    )

    # Stats
    statter = ManyExperimentStats(log_dirs, legends, save_dir)
    statter.many_single_experiments_stats()
