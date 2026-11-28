"""Explicit seed-relative UMI mapping for simulation on a different robot.

P_robot(t) = P_robot(0) @ inv(P_umi(0)) @ P_umi(t).
This is a declared motion-transfer policy, NOT hardware calibration X/Y.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp
from .model import COMPONENTS, pose_matrix, matrix_pose, sha256
from .execution_plan import replay_module
from .galaxea import SIM_SCHEMA


def prepare(robot, start_path, source, output, *, input_frame, source_hz=None,
            timestamp_column=None, target_hz=30., speed=1., torso_mode='hold', max_gap=.1):
    if Path(output).exists():
        raise ValueError('output exists; use a new path')
    for name, value in [('target_hz', target_hz), ('speed', speed), ('max_gap', max_gap)]:
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be positive and finite')
    if input_frame not in ('parent', 'global') or torso_mode not in ('hold', 'relative'):
        raise ValueError('explicit frame and torso policy required')
    frame = pd.read_parquet(source)
    if len(frame) < 2:
        raise ValueError('at least two UMI samples required')
    if timestamp_column:
        t = frame[timestamp_column].to_numpy(float)
        time_source = {'column': timestamp_column, 'unit': 'seconds (explicit caller contract)'}
    elif source_hz is not None and np.isfinite(source_hz) and source_hz > 0:
        t = np.arange(len(frame))/source_hz
        time_source = {'source_hz': source_hz, 'assumed_uniform': True}
    else:
        raise ValueError('provide timestamp column in seconds or explicit source Hz')
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0) or np.any(np.diff(t) > max_gap):
        raise ValueError('invalid timestamps or recording gap; split recording before preparation')
    t = (t-t[0])/speed
    poses = {}
    for c in COMPONENTS:
        values = np.stack(frame[f'{c}_cmd_cart_pos'].to_numpy()).astype(float)
        if values.shape != (len(t), 6) or not np.isfinite(values).all():
            raise ValueError(f'{c} requires finite [xyz metres, rotation vector radians] samples')
        poses[c] = np.asarray([pose_matrix(v) for v in values])
    if input_frame == 'global':
        for c in ('leftarm', 'rightarm'):
            poses[c] = np.linalg.inv(poses['torso']) @ poses[c]
    seed, record = robot.load_start(start_path)
    rp = replay_module()
    profile = rp.get_profile('gripper_without_base')
    live = robot.live_state(profile, record)
    # Uniform execution grid; no extrapolation or hidden duration stretching.
    query = np.arange(int(np.floor(t[-1]*target_hz))+1)/target_hz
    if len(query) < 2:
        raise ValueError('duration too short for target Hz')
    actions = np.tile(rp._start_action_from_state(live, profile), (len(query), 1))
    for c in COMPONENTS:
        if c == 'torso' and torso_mode == 'hold':
            continue
        mapped = pose_matrix(live[c]) @ np.linalg.inv(poses[c][0]) @ poses[c]
        xyz = np.column_stack([np.interp(query, t, mapped[:, k, 3]) for k in range(3)])
        rot = Slerp(t, Rotation.from_matrix(mapped[:, :3, :3]))(query).as_rotvec()
        actions[:, slice(*profile.pose_slices[c])] = np.c_[xyz, rot]
    meta = {'schema_name': SIM_SCHEMA, 'schema_version': rp.SCHEMA_VERSION, 'profile': profile.name,
            'coordinate_frame': 'parent', 'replay_mode': 'absolute', 'prepared_action_dim': 20,
            'execution_action_dim': 20, 'frame_count': len(query), 'target_hz': target_hz,
            'layout': rp._layout_metadata(profile), 'target_hardware_config_id': robot.spec['hardware_config_id'],
            'simulation_only': True, 'mapping': 'seed-relative: robot0 @ inv(umi0) @ umi(t), no spatial scaling',
            'torso_policy': torso_mode, 'input_frame': input_frame,
            'source': {'path': str(Path(source).resolve()), 'sha256': sha256(source)},
            'source_time': time_source, 'speed': speed, 'max_source_gap_s': max_gap,
            'source_relative_time_s': (query*speed).tolist(),
            'start_sha256': sha256(start_path), 'model_spec_sha256': robot.provenance['spec_sha256'],
            'limitations': ['simulation motion transfer, not X/Y calibration', 'gripper commands held at seed',
                            'no TrackingState column inference; caller must provide valid UMI segments'],
            'discarded_tail_s': float(t[-1]-query[-1])}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open('xb') as stream:
        np.savez_compressed(stream, actions=actions, metadata=json.dumps(meta))
    return meta
