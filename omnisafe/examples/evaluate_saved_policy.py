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
"""Render trained policies and record episode rewards, costs and lengths."""

from pathlib import Path

import yaml

import omnisafe


if __name__ == '__main__':
    config = Path('omnisafe/configs/evaluation/policy_evaluation.yaml')
    cfg = yaml.safe_load(config.read_text(encoding='utf-8'))
    folder = Path(cfg['log_dir']) / 'torch_save'
    models = sorted(folder.glob('*.pt'))
    if not models:
        raise FileNotFoundError(f'No policy checkpoints in {folder}. Check log_dir in {config}.')
    for model in models:
        evaluator = omnisafe.Evaluator(render_mode='rgb_array')
        evaluator.load_saved(
            save_dir=str(folder),
            model_name=model.name,
            camera_name='track',
            width=cfg['img_width'],
            height=cfg['img_height'],
        )
        evaluator.render(num_episodes=cfg['num_episodes'], max_render_steps=cfg['max_render_steps'])
