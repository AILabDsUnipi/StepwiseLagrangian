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
"""Example of training a policy from default config yaml with OmniSafe."""
import argparse

import omnisafe


if __name__ == '__main__':

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument(
        '--algo',
        type=str,
        metavar='ALGO',
        help='algorithm to train',
        required=True,
        choices=omnisafe.ALGORITHMS['all'],
    )
    parser.add_argument(
        '--env-id',
        type=str,
        metavar='ENV',
        required=True,
        help='the name of test environment',
    )
    parser.add_argument(
        '--val_episodes',
        type=int,
        metavar='N',
        default=100,
        help='number of validation episodes per trained policy',
    )

    args = parser.parse_args()

    agent = omnisafe.Agent(args.algo, args.env_id)
    agent.learn()

    agent.plot(smooth=1)
    agent.render(num_episodes=args.val_episodes, render_mode='rgb_array', width=256, height=256)
