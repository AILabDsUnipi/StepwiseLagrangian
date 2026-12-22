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
"""Safe Reinforcement Learning algorithms."""

import itertools
from types import MappingProxyType

from omnisafe.algorithms import model_based, off_policy, offline, on_policy, registry
from omnisafe.algorithms.base_algo import BaseAlgo

# Model-based Safe
from omnisafe.algorithms.model_based import CAPPETS, CCEPETS, LOOP, PETS, RCEPETS, SafeLOOP

# Off-Policy Safe
from omnisafe.algorithms.off_policy import (
    CRABS,
    DDPG,
    DDPGPID,
    SAC,
    SACPID,
    TD3,
    TD3PID,
    DDPGLag,
    SACLag,
    TD3Lag,
    FAC,
    RCRL,
)

# Offline Safe
from omnisafe.algorithms.offline import BCQ, CCRR, CRR, VAEBC, BCQLag, COptiDICE

# On-Policy Safe
from omnisafe.algorithms.on_policy import (
    CPO,
    CPPOPID,
    CUP,
    FOCOPS,
    IPO,
    P3O,
    PCPO,
    PDO,
    PPO,
    RCPO,
    RCO,
    RESPO,
    RESPOSoft,
    SWPPOLag,
    SWTRPOLag,
    TRPO,
    TRPOPID,
    NaturalPG,
    OnCRPO,
    PolicyGradient,
    PPOEarlyTerminated,
    PPOLag,
    PPOSaute,
    PPOSimmerPID,
    TRPOEarlyTerminated,
    TRPOLag,
    TRPOSaute,
    TRPOSimmerPID,
)


_families = {
    'on-policy': on_policy,
    'off-policy': off_policy,
    'model-based': model_based,
    'offline': offline,
}
__all__ = tuple(itertools.chain.from_iterable(family.__all__ for family in _families.values()))
ALGORITHMS = {
    key: tuple(registry.algorithm_name(getattr(family, name)) for name in family.__all__)
    for key, family in _families.items()
}

ALGORITHM2TYPE = {
    algo: algo_type for algo_type, algorithms in ALGORITHMS.items() for algo in algorithms
}

ALGORITHMS['all'] = tuple(ALGORITHM2TYPE)

assert len(ALGORITHM2TYPE) == len(__all__), 'Duplicate algorithm names found.'

ALGORITHMS = MappingProxyType(ALGORITHMS)  # make this immutable
ALGORITHM2TYPE = MappingProxyType(ALGORITHM2TYPE)  # make this immutable

del _families, itertools, MappingProxyType
