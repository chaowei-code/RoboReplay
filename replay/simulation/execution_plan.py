"""Use the same pure action builders as the offline execution contract."""
from dataclasses import dataclass
import numpy as np
from .model import COMPONENTS, pose_matrix


def replay_module():
    # Supports both python -m replay.simulation and the standalone script.
    try:
        from replay import udas_replay
    except ImportError:
        import udas_replay
    return udas_replay


@dataclass
class ExecutionPlan:
    actions: np.ndarray
    time: np.ndarray
    phase: np.ndarray
    prepared_frame: np.ndarray
    targets: np.ndarray
    active: tuple
    hz: float
    metadata: dict


def build_plan(actions, metadata, robot, start_record, *, side='arms', replay_torso=False,
               transition=0., return_time=0., torso_z_align='recorded'):
    replay = replay_module()
    replay.validate_trajectory(actions, metadata)
    profile = replay.get_profile(metadata['profile'])
    if profile.has_base or metadata.get('coordinate_frame') != 'parent' or metadata.get('replay_mode', 'absolute') != 'absolute':
        raise ValueError('v1 supports without-base parent absolute trajectories only')
    if metadata.get('layout') != replay._layout_metadata(profile):
        raise ValueError('trajectory layout does not match the hardware profile')
    if replay.torso_retarget_from_metadata(metadata) != 'robot-anchor' and torso_z_align != 'recorded':
        raise ValueError('retarget modes require recorded torso Z alignment')
    hz = float(metadata['target_hz'])
    live = robot.live_state(profile, start_record)
    active, eefs, base = replay._active_replay_components(profile, side, replay_torso, True)
    execution, nt = replay.build_execution_actions(actions, profile, live, hz, transition,
                                                    'vertical', None, torso_z_align=torso_z_align)
    execution = replay._hold_inactive_components(execution, live, profile, active, eefs, base)
    before_return = len(execution)
    execution, nr = replay.append_return_to_start(execution, live, return_time, hz, profile)
    phase = np.full(len(execution), 'replay', dtype='<U10')
    phase[:nt] = 'transition'
    if nr:
        phase[-nr:] = 'return'
    source = np.full(len(execution), -1, dtype=int)
    if nt:
        source[nt:before_return] = np.arange(1, len(actions))
        source[nt-1] = 0
    else:
        source[:before_return] = np.arange(len(actions))
    targets = np.empty((len(execution), 3, 4, 4))
    for i, action in enumerate(execution):
        poses = {c: pose_matrix(action[slice(*profile.pose_slices[c])]) for c in COMPONENTS}
        torso = robot.world_base @ poses['torso']
        targets[i] = [torso, torso @ poses['leftarm'], torso @ poses['rightarm']]
    return ExecutionPlan(execution, np.arange(1, len(execution)+1)/hz, phase, source,
                         targets, active, hz,
                         {'prepared_metadata': metadata, 'side': side, 'replay_torso': replay_torso,
                          'transition_time': transition, 'return_time': return_time,
                          'torso_z_align': torso_z_align,
                          'clock': 'nominal control ticks; no wallclock skip simulation',
                          'source_mapping': 'prepared_frame indexes prepared NPZ; -1 is generated motion'})
