"""Build a reproducible fixed-chassis R1 Pro demo from existing GMR assets.

Source meshes are referenced, not copied or modified. This is a kinematic model,
not a validated Galaxea controller. The gripper fingers in GMR MJCF are absent.
"""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from .model import RobotModel, matrix_pose, sha256
from .execution_plan import replay_module

SIM_SCHEMA = 'replay_verify.simulation.trajectory'


def setup(gmr_root, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    assets = Path(gmr_root).resolve()/'assets/galaxea_r1pro'
    source = assets/'r1_pro.xml'
    urdf = assets/'r1_pro_with_gripper.urdf'
    tree = ET.parse(source)
    root = tree.getroot()
    dependencies = [source, urdf]
    for element in root.findall('./asset/*'):
        if element.get('file'):
            path = (assets/element.get('file')).resolve()
            element.set('file', str(path))
            dependencies.append(path)
    base = root.find(".//body[@name='base_link']")
    for joint in list(base.findall('joint')):
        base.remove(joint)  # Fix chassis; wheel/steering DOFs are frozen by the spec.
    for body in root.findall('.//body'):
        for i, geom in enumerate(body.findall('geom')):
            geom.set('name', f"{body.get('name')}_geom_{i}")
    # TCP explicitly uses the gripper-body origin from the supplied MJCF geom.
    for side in ('left', 'right'):
        body = root.find(f".//body[@name='{side}_arm_link7']")
        ET.SubElement(body, 'site', name=f'{side}_tcp', pos='-0.0295 0 -0.16065', size='.01')
    ET.SubElement(root.find(".//body[@name='torso_link4']"), 'site', name='torso_command', size='.01')
    model_path = output/'r1pro_fixed.xml'
    tree.write(model_path, encoding='unicode')
    m = mj.MjModel.from_xml_path(str(model_path))
    names = [m.joint(i).name for i in range(m.njnt)]
    groups = {'torso': [f'torso_joint{i}' for i in range(1, 5)],
              'leftarm': [f'left_arm_joint{i}' for i in range(1, 8)],
              'rightarm': [f'right_arm_joint{i}' for i in range(1, 8)]}
    moving = {j for v in groups.values() for j in v}
    groups['fixed'] = [n for n in names if n not in moving]
    limits = {}
    for joint in ET.parse(urdf).getroot().findall('joint'):
        lim = joint.find('limit')
        if joint.get('name') in names and lim is not None and lim.get('velocity'):
            limits[joint.get('name')] = {'velocity': float(lim.get('velocity')), 'source': str(urdf)}
    # Deliberately declared partial collision coverage, no heuristic all-body grouping.
    left = [m.geom(i).name for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith('left_arm_link')]
    right = [m.geom(i).name for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith('right_arm_link')]
    pairs = [[a, b] for a in left for b in right]
    pairs += [[a, 'floor'] for a in left+right]
    spec = {'schema_version': 1, 'hardware_config_id': 'gmr-galaxea-r1pro-fixed-v1',
            'model_path': 'r1pro_fixed.xml', 'base_body': 'base_link',
            'frames': {c: {'type': 'site', 'name': n} for c, n in [('torso', 'torso_command'), ('leftarm', 'left_tcp'), ('rightarm', 'right_tcp')]},
            'joint_groups': groups, 'limits': limits, 'collision_pairs': pairs,
            'collision_coverage': {'complete': False, 'notes': 'Cross-arm and arm-floor mesh convex-hull checks only; torso/same-arm/tools/environment not audited.'},
            'model_validated': False, 'asset_manifest_complete': True,
            'asset_files': [str(p) for p in dependencies],
            'source_model': {'path': str(source), 'sha256': sha256(source)},
            'notes': 'GMR MJCF fixed chassis; source URDF velocity limits; no authoritative acceleration limits; gripper fingers absent.'}
    (output/'model.json').write_text(json.dumps(spec, indent=2))
    q = {n: 0. for n in names}
    for side in ('left', 'right'):
        q[f'{side}_arm_joint1'] = -.3
        q[f'{side}_arm_joint2'] = .35 if side == 'left' else -.35
        q[f'{side}_arm_joint4'] = -.7
    start = {'hardware_config_id': spec['hardware_config_id'], 'source': 'synthetic bent-arm demonstration, not hardware readback',
             'joint_positions': q, 'eef_positions': {'leftarm': [0.], 'rightarm': [0.]}}
    (output/'start.json').write_text(json.dumps(start, indent=2))
    robot = RobotModel(output/'model.json')
    seed, record = robot.load_start(output/'start.json')
    rp = replay_module()
    profile = rp.get_profile('gripper_without_base')
    count, hz = 121, 30.
    actions = []
    for t in np.arange(count)/hz:
        current = seed.copy()
        for side in ('left', 'right'):
            j = m.joint(f'{side}_arm_joint4').id
            current[m.jnt_qposadr[j]] += .12*np.sin(2*np.pi*t/4.)
        current[m.jnt_qposadr[m.joint('torso_joint4').id]] += .04*np.sin(2*np.pi*t/4.)
        robot.set_q(current)
        actions.append(rp._start_action_from_state(robot.live_state(profile, record), profile))
    meta = {'schema_name': SIM_SCHEMA, 'schema_version': rp.SCHEMA_VERSION, 'profile': profile.name,
            'coordinate_frame': 'parent', 'replay_mode': 'absolute', 'prepared_action_dim': 20,
            'execution_action_dim': 20, 'frame_count': count, 'target_hz': hz,
            'layout': rp._layout_metadata(profile), 'target_hardware_config_id': spec['hardware_config_id'],
            'simulation_only': True, 'source': 'synthetic FK roundtrip; NOT recorded UMI or production trajectory'}
    np.savez_compressed(output/'demo_trajectory.npz', actions=np.asarray(actions), metadata=json.dumps(meta))
    print(f'Created {output}/model.json, start.json, demo_trajectory.npz', flush=True)
    return output
