"""Explicit fixed-base model contract; never infer joint or collision mappings."""
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

COMPONENTS = ('torso', 'leftarm', 'rightarm')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pose_matrix(pose):
    t = np.eye(4)
    t[:3, 3] = pose[:3]
    t[:3, :3] = Rotation.from_rotvec(pose[3:]).as_matrix()
    return t


def matrix_pose(t):
    return np.r_[t[:3, 3], Rotation.from_matrix(t[:3, :3]).as_rotvec()]


class RobotModel:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.spec = json.loads(self.path.read_text())
        s = self.spec
        if s.get('schema_version') != 1 or not s.get('hardware_config_id'):
            raise ValueError('model spec requires schema_version=1 and hardware_config_id')
        self.model_path = (self.path.parent / s['model_path']).resolve()
        self.model = mj.MjModel.from_xml_path(str(self.model_path))
        m = self.model
        if any(int(t) not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)) for t in m.jnt_type):
            raise ValueError('v1 requires fixed base and scalar hinge/slide joints; free/ball joints unsupported')
        self.joint_names = [m.joint(i).name for i in range(m.njnt)]
        if any(not n for n in self.joint_names):
            raise ValueError('every joint must have an explicit name')
        self.qadr = np.array(m.jnt_qposadr, dtype=int)
        self.dadr = np.array(m.jnt_dofadr, dtype=int)
        self.groups = s['joint_groups']
        if set(self.groups) != set(COMPONENTS) | {'fixed'}:
            raise ValueError('joint_groups must contain torso, leftarm, rightarm, fixed')
        listed = [j for group in self.groups.values() for j in group]
        if len(listed) != len(set(listed)) or set(listed) != set(self.joint_names):
            raise ValueError('joint_groups must partition every model joint exactly once')
        self.frames = s['frames']
        if set(self.frames) != set(COMPONENTS):
            raise ValueError('frames must map torso, leftarm, rightarm to body/site TCP frames')
        for f in self.frames.values():
            if f['type'] not in ('body', 'site'):
                raise ValueError('frame type must be body or site')
            getattr(m, f['type'])(f['name'])  # Resolve immediately.
        self.base_id = m.body(s['base_body']).id
        b = self.base_id
        while b:
            if m.body_jntnum[b]:
                raise ValueError('base_body must be rigidly fixed to world')
            b = int(m.body_parentid[b])
        self.data = mj.MjData(m)
        mj.mj_forward(m, self.data)
        self.world_base = self.body_matrix(self.base_id)
        self.pairs = []
        seen = set()
        for a, b in s.get('collision_pairs', []):
            ids = (m.geom(a).id, m.geom(b).id)
            key = tuple(sorted(ids))
            if ids[0] == ids[1] or key in seen:
                raise ValueError('collision pairs must be distinct and unique')
            seen.add(key)
            self.pairs.append(ids)
        self.limits = s.get('limits', {})
        for name, limit in self.limits.items():
            if name not in self.joint_names:
                raise ValueError(f'unknown limit joint: {name}')
            for field in ('velocity', 'acceleration'):
                if field in limit and (not np.isfinite(limit[field]) or limit[field] <= 0 or not limit.get('source')):
                    raise ValueError('positive dynamic limits require a declared source')
        self.provenance = {'spec_path': str(self.path), 'spec_sha256': sha256(self.path),
                           'model_path': str(self.model_path), 'model_sha256': sha256(self.model_path),
                           'hardware_config_id': s['hardware_config_id'],
                           'assets': []}
        for asset in s.get('asset_files', []):
            p = (self.path.parent / asset).resolve()
            self.provenance['assets'].append({'path': str(p), 'sha256': sha256(p)})

    def body_matrix(self, body_id):
        t = np.eye(4)
        t[:3, 3] = self.data.xpos[body_id]
        t[:3, :3] = self.data.xmat[body_id].reshape(3, 3)
        return t

    def set_q(self, q):
        q = np.asarray(q, float)
        if q.shape != (self.model.nq,) or not np.isfinite(q).all():
            raise ValueError('qpos must be a finite complete model vector')
        self.data.qpos[:] = q
        mj.mj_forward(self.model, self.data)

    def frame_matrix(self, component):
        f = self.frames[component]
        if f['type'] == 'body':
            return self.body_matrix(self.model.body(f['name']).id)
        i = self.model.site(f['name']).id
        t = np.eye(4)
        t[:3, 3] = self.data.site_xpos[i]
        t[:3, :3] = self.data.site_xmat[i].reshape(3, 3)
        return t

    def load_start(self, path):
        record = json.loads(Path(path).read_text())
        if record.get('hardware_config_id') != self.spec['hardware_config_id'] or not record.get('source'):
            raise ValueError('start state requires matching hardware_config_id and source')
        joints = record['joint_positions']
        if set(joints) != set(self.joint_names):
            raise ValueError('start joint_positions must name every model joint')
        q = self.model.qpos0.copy()
        q[self.qadr] = [joints[n] for n in self.joint_names]
        self.set_q(q)
        limited = self.model.jnt_limited.astype(bool)
        values = q[self.qadr]
        if np.any(values[limited] < self.model.jnt_range[limited, 0]) or np.any(values[limited] > self.model.jnt_range[limited, 1]):
            raise ValueError('start state violates model joint limits')
        return q, record

    def live_state(self, profile, start_record):
        torso = self.frame_matrix('torso')
        state = {'torso': matrix_pose(np.linalg.inv(self.world_base) @ torso)}
        for arm in ('leftarm', 'rightarm'):
            state[arm] = matrix_pose(np.linalg.inv(torso) @ self.frame_matrix(arm))
            hand = np.asarray(start_record['eef_positions'][arm], float)
            if hand.shape != (profile.eef_dof,) or not np.isfinite(hand).all():
                raise ValueError('eef_positions must match the replay hardware profile')
            state[f'{arm}_eef'] = hand
        return state
