"""Standalone offline action contract. No robot transport or calibration data."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Iterable
from pathlib import Path
import math, json
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
SCHEMA_NAME = 'roboreplay.offline.trajectory'
SCHEMA_VERSION = 2
REPLAY_SIDES = ('left', 'right', 'arms', 'torso', 'both')
class ReplayError(ValueError):
    """A user-facing replay error with an actionable reason."""

@dataclass(frozen=True)
class HardwareProfile:
    name: str
    structure: str
    eef_type: str
    eef_dof: int
    has_base: bool
    prepared_action_dim: int
    execution_action_dim: int
    supported_frames: tuple[str, ...]
    pose_slices: dict[str, tuple[int, int]]
    eef_slices: dict[str, tuple[int, int]]
    base_slice: tuple[int, int] | None = None

PROFILES: dict[str, HardwareProfile] = {'threefinger_without_base': HardwareProfile(name='threefinger_without_base', structure='wholebody_without_base', eef_type='threefinger', eef_dof=4, has_base=False, prepared_action_dim=26, execution_action_dim=26, supported_frames=('parent', 'global'), pose_slices={'leftarm': (0, 6), 'rightarm': (10, 16), 'torso': (20, 26)}, eef_slices={'leftarm': (6, 10), 'rightarm': (16, 20)}), 'gripper_without_base': HardwareProfile(name='gripper_without_base', structure='wholebody_without_base', eef_type='gripper', eef_dof=1, has_base=False, prepared_action_dim=20, execution_action_dim=20, supported_frames=('parent', 'global'), pose_slices={'leftarm': (0, 6), 'rightarm': (7, 13), 'torso': (14, 20)}, eef_slices={'leftarm': (6, 7), 'rightarm': (13, 14)}), 'gripper_with_base': HardwareProfile(name='gripper_with_base', structure='wholebody', eef_type='gripper', eef_dof=1, has_base=True, prepared_action_dim=20, execution_action_dim=23, supported_frames=('global',), pose_slices={'leftarm': (0, 6), 'rightarm': (7, 13), 'torso': (14, 20)}, eef_slices={'leftarm': (6, 7), 'rightarm': (13, 14)}, base_slice=(20, 23))}

def get_profile(name: str) -> HardwareProfile:
    try:
        return PROFILES[name]
    except KeyError as exc:
        raise ReplayError(f'unknown hardware profile {name!r}; expected one of {sorted(PROFILES)}') from exc

def _slice_tuple(value: tuple[int, int]) -> slice:
    return slice(value[0], value[1])

def _layout_metadata(profile: HardwareProfile) -> dict[str, Any]:
    layout: dict[str, Any] = {f'{name}_cmd_cart_pos': list(bounds) for name, bounds in profile.pose_slices.items()}
    eef_name = 'hand' if profile.eef_type == 'threefinger' else 'gripper'
    layout.update({f'{name}_{eef_name}_cmd_pos': list(bounds) for name, bounds in profile.eef_slices.items()})
    if profile.base_slice is not None:
        layout['base_cmd_pose'] = list(profile.base_slice)
    return layout

def _active_replay_components(profile: HardwareProfile, replay_side: str, replay_torso: bool=False, replay_eef: bool=True) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    """Return active Cartesian components, end-effector sides, and base control."""
    if replay_side not in REPLAY_SIDES:
        raise ReplayError(f'--replay-side must be one of {list(REPLAY_SIDES)}, got {replay_side!r}')
    if replay_side == 'both':
        eef_sides = ('left', 'right') if replay_eef else ()
        return (('torso', 'leftarm', 'rightarm'), eef_sides, profile.has_base)
    if replay_side == 'arms':
        eef_sides = ('left', 'right') if replay_eef else ()
        poses = ('torso', 'leftarm', 'rightarm') if replay_torso else ('leftarm', 'rightarm')
        return (poses, eef_sides, bool(replay_torso and profile.has_base))
    if replay_side == 'torso':
        return (('torso',), (), False)
    poses = ('torso', f'{replay_side}arm') if replay_torso else (f'{replay_side}arm',)
    eef_sides = (replay_side,) if replay_eef else ()
    return (poses, eef_sides, bool(replay_torso and profile.has_base))

def _hold_inactive_components(actions: np.ndarray, live_state: dict[str, Any], profile: HardwareProfile, active_pose_components: Iterable[str], active_eef_sides: Iterable[str], control_base: bool) -> np.ndarray:
    """Keep unselected components at the pre-run live state in stored actions."""
    result = np.asarray(actions, dtype=np.float32).copy()
    active_poses = set(active_pose_components)
    active_eefs = set(active_eef_sides)
    for component, bounds in profile.pose_slices.items():
        if component not in active_poses:
            result[:, _slice_tuple(bounds)] = np.asarray(live_state[component], dtype=np.float32)
    for side, bounds in profile.eef_slices.items():
        short_side = side.removesuffix('arm')
        if short_side not in active_eefs:
            result[:, _slice_tuple(bounds)] = np.asarray(live_state[f'{side}_eef'], dtype=np.float32)
    if profile.base_slice is not None and (not control_base):
        result[:, _slice_tuple(profile.base_slice)] = np.asarray(live_state['base'], dtype=np.float32)
    return result

def _angle_difference(target: float, current: float) -> float:
    return math.atan2(math.sin(target - current), math.cos(target - current))

def _start_action_from_state(state: dict[str, Any], profile: HardwareProfile) -> np.ndarray:
    action = np.zeros(profile.execution_action_dim, dtype=np.float32)
    for component, bounds in profile.pose_slices.items():
        action[_slice_tuple(bounds)] = np.asarray(state[component], dtype=np.float32)
    for side, bounds in profile.eef_slices.items():
        action[_slice_tuple(bounds)] = np.asarray(state[f'{side}_eef'], dtype=np.float32)
    if profile.base_slice is not None:
        action[_slice_tuple(profile.base_slice)] = np.asarray(state['base'], dtype=np.float32)
    return action

def _interpolate_transition(start: np.ndarray, target: np.ndarray, seconds: float, control_hz: float, profile: HardwareProfile) -> np.ndarray:
    if seconds == 0:
        return np.empty((0, profile.execution_action_dim), dtype=np.float32)
    if seconds < 3:
        raise ReplayError(f'--transition-time must be 0 or >=3.0 seconds, got {seconds}')
    count = max(1, round(seconds * control_hz))
    alpha = np.arange(1, count + 1, dtype=np.float64) / count
    result = start[None, :] + alpha[:, None] * (target - start)[None, :]
    for bounds in profile.pose_slices.values():
        rot_slice = slice(bounds[0] + 3, bounds[1])
        slerp = Slerp([0.0, 1.0], Rotation.from_rotvec(np.stack([start[rot_slice], target[rot_slice]])))
        result[:, rot_slice] = slerp(alpha).as_rotvec()
    if profile.base_slice is not None:
        yaw_index = profile.base_slice[0] + 2
        yaw_delta = _angle_difference(float(target[yaw_index]), float(start[yaw_index]))
        result[:, yaw_index] = start[yaw_index] + alpha * yaw_delta
    return result.astype(np.float32)

def append_return_to_start(execution_actions: np.ndarray, live_state: dict[str, Any], return_time: float, control_hz: float, profile: HardwareProfile) -> tuple[np.ndarray, int]:
    """Append a safety-monitored interpolation back to the pre-run live pose."""
    if not math.isfinite(return_time) or (return_time != 0 and return_time < 3):
        raise ReplayError(f'--return-time must be exactly 0 (disabled) or >=3.0 seconds, got {return_time}')
    if return_time == 0:
        return (execution_actions.astype(np.float32, copy=False), 0)
    if len(execution_actions) == 0:
        raise ReplayError('cannot append return-to-start motion to an empty trajectory')
    initial_action = _start_action_from_state(live_state, profile)
    return_actions = _interpolate_transition(execution_actions[-1], initial_action, return_time, control_hz, profile)
    return (np.vstack([execution_actions, return_actions]).astype(np.float32), len(return_actions))
def torso_retarget_from_metadata(metadata):
    return 'robot-anchor'

def validate_trajectory(actions, metadata):
    if metadata.get('schema_name') != SCHEMA_NAME or metadata.get('schema_version') != SCHEMA_VERSION:
        raise ReplayError('unsupported offline trajectory schema')
    profile = get_profile(metadata.get('profile'))
    if profile.has_base or metadata.get('coordinate_frame') != 'parent' or metadata.get('replay_mode') != 'absolute':
        raise ReplayError('only fixed-base parent absolute targets are supported')
    if actions.ndim != 2 or len(actions) == 0 or actions.shape[1] != profile.prepared_action_dim or not np.isfinite(actions).all():
        raise ReplayError('invalid action array')
    if metadata.get('frame_count') != len(actions) or metadata.get('layout') != _layout_metadata(profile):
        raise ReplayError('frame count or layout mismatch')
    for field, value in [('prepared_action_dim',profile.prepared_action_dim), ('execution_action_dim',profile.execution_action_dim)]:
        if metadata.get(field) != value: raise ReplayError('action dimension mismatch')
    hz = metadata.get('target_hz',0)
    if not isinstance(hz,(int,float)) or not math.isfinite(hz) or hz <= 0: raise ReplayError('invalid target Hz')

def load_trajectory(path):
    with np.load(path, allow_pickle=False) as z:
        actions=np.asarray(z['actions'],float)
        metadata=json.loads(str(z['metadata'].item()))
    validate_trajectory(actions,metadata)
    return actions,metadata

def build_execution_actions(prepared_actions, profile, live_state, control_hz, transition_time,
                            torso_decompose_version, target_torso_z, torso_z_align='recorded'):
    if profile.has_base or target_torso_z is not None:
        raise ReplayError('fixed-base only')
    if torso_z_align not in ('live','recorded') or not math.isfinite(transition_time):
        raise ReplayError('invalid alignment or transition time')
    actions=np.array(prepared_actions,dtype=np.float32,copy=True)
    if torso_z_align == 'live':
        z=profile.pose_slices['torso'][0]+2
        actions[:,z]+=live_state['torso'][2]-actions[0,z]
    if transition_time == 0: return actions,0
    transition=_interpolate_transition(_start_action_from_state(live_state,profile),actions[0],transition_time,control_hz,profile)
    return (np.vstack([transition,actions[1:]]) if len(actions)>1 else transition),len(transition)
