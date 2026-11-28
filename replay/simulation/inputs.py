"""Simulation artifacts cannot be passed to the generic trajectory loader."""
import json
import numpy as np
from .execution_plan import replay_module
from .galaxea import SIM_SCHEMA


def load_input(path, robot):
    rp = replay_module()
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {'actions', 'metadata'}:
            raise ValueError('input requires actions and metadata only')
        actions = np.asarray(z['actions'], dtype=float)
        metadata = json.loads(str(z['metadata'].item()))
    if metadata.get('schema_name') == SIM_SCHEMA:
        if metadata.get('simulation_only') is not True:
            raise ValueError('simulation schema requires simulation_only=true')
        metadata['original_schema_name'] = SIM_SCHEMA
        metadata['schema_name'] = rp.SCHEMA_NAME
    if robot.spec['hardware_config_id'].startswith('gmr-') and metadata.get('target_hardware_config_id') != robot.spec['hardware_config_id']:
        raise ValueError('cross-robot input requires an explicit target mapping; use prepare-umi for seed-relative simulation')
    rp.validate_trajectory(actions, metadata)
    return actions, metadata
