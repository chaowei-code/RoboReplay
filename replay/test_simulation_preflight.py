"""Synthetic fixed-base robot tests. No ROS, hardware, or user data needed."""
import json
from pathlib import Path
import tempfile
import unittest
import importlib.util
if not all(importlib.util.find_spec(x) for x in ('mujoco', 'mink')):
    raise unittest.SkipTest('optional simulation dependencies not installed')
import numpy as np
from simulation.model import RobotModel, COMPONENTS
from simulation.execution_plan import build_plan, replay_module
from simulation.preflight import run, save


class SimulationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        xml = '''<mujoco><compiler angle="radian"/><option gravity="0 0 0"/>
        <default><joint damping="1"/><geom type="sphere" size=".02" mass="1"/></default>
        <worldbody><geom name="obstacle" pos=".15 .2 .5"/><body name="base">
        <body name="torso" pos="0 0 .5"><joint name="tz" type="slide" axis="0 0 1" range="-.1 .1"/><geom name="torso_geom"/><site name="t"/>
        <body name="left" pos="0 .2 0"><joint name="lx" type="slide" axis="1 0 0" range="-.5 .5"/><geom name="left_geom"/><site name="l"/></body>
        <body name="right" pos="0 -.2 0"><joint name="rx" type="slide" axis="1 0 0" range="-.5 .5"/><geom name="right_geom"/><site name="r"/></body>
        </body></body></worldbody></mujoco>'''
        (self.root/'robot.xml').write_text(xml)
        spec = {'schema_version': 1, 'hardware_config_id': 'synthetic', 'model_path': 'robot.xml',
                'base_body': 'base', 'frames': {c: {'type': 'site', 'name': name} for c, name in zip(COMPONENTS, ['t', 'l', 'r'])},
                'joint_groups': {'torso': ['tz'], 'leftarm': ['lx'], 'rightarm': ['rx'], 'fixed': []},
                'limits': {j: {'velocity': 1., 'acceleration': 10., 'source': 'synthetic'} for j in ['tz', 'lx', 'rx']}}
        (self.root/'model.json').write_text(json.dumps(spec))
        start = {'hardware_config_id': 'synthetic', 'source': 'synthetic zero',
                 'joint_positions': {'tz': 0., 'lx': 0., 'rx': 0.},
                 'eef_positions': {'leftarm': [0.], 'rightarm': [0.]}}
        (self.root/'start.json').write_text(json.dumps(start))
        self.robot = RobotModel(self.root/'model.json')
        self.seed, self.start = self.robot.load_start(self.root/'start.json')
        rp = replay_module()
        self.profile = rp.get_profile('gripper_without_base')
        self.meta = dict(schema_name=rp.SCHEMA_NAME, schema_version=rp.SCHEMA_VERSION,
                         profile=self.profile.name, coordinate_frame='parent', replay_mode='absolute',
                         prepared_action_dim=20, execution_action_dim=20, frame_count=6,
                         target_hz=10., layout=rp._layout_metadata(self.profile))
        live = self.robot.live_state(self.profile, self.start)
        self.actions = np.tile(rp._start_action_from_state(live, self.profile), (6, 1))
        self.actions[:, 0] = np.arange(6)*.01

    def tearDown(self):
        self.temp.cleanup()

    def plan(self, **kwargs):
        self.robot.set_q(self.seed)
        return build_plan(self.actions, self.meta, self.robot, self.start, **kwargs)

    def test_solve_preserves_targets_and_freezes_inactive(self):
        plan = self.plan(side='left')
        before = plan.targets.copy()
        summary, result = run(self.robot, plan, self.seed)
        self.assertTrue(result['success'].all(), summary)
        np.testing.assert_array_equal(plan.targets, before)
        np.testing.assert_allclose(result['qpos'][:, [0, 2]], 0., atol=1e-10)
        self.assertEqual(summary['status'], 'INCOMPLETE')
        save(self.root/'out', summary, result)
        self.assertTrue((self.root/'out'/'REPORT.md').exists())

    def test_unreachable_is_unresolved_not_success(self):
        self.actions[:, 0] = 2.
        summary, result = run(self.robot, self.plan(side='left'), self.seed, max_iterations=10)
        self.assertFalse(result['success'].any())
        self.assertEqual(summary['status'], 'SOLVER_UNRESOLVED')

    def test_transition_return_matches_production_builder(self):
        plan = self.plan(side='left', transition=3., return_time=3.)
        self.assertEqual(len(plan.actions), 65)
        self.assertEqual((plan.phase == 'transition').sum(), 30)
        self.assertEqual((plan.phase == 'return').sum(), 30)
        self.assertEqual(plan.prepared_frame[29], 0)
        np.testing.assert_allclose(plan.actions[-1], self.actions[0])
        np.testing.assert_allclose(plan.targets[0, 1, :3, 3], [0, .2, .5], atol=1e-7)

    def test_dynamic_limit_includes_initial_edge(self):
        self.actions[:, 0] = .25
        summary, result = run(self.robot, self.plan(side='left'), self.seed)
        self.assertTrue(result['success'].all())
        self.assertTrue(any(e['kind'] == 'joint_velocity_limit' and e['start_frame'] == 0 for e in summary['events']))

    def test_frame_edge_collision_detected(self):
        spec = self.robot.spec.copy()
        spec['collision_pairs'] = [['left_geom', 'obstacle']]
        (self.root/'model.json').write_text(json.dumps(spec))
        self.robot = RobotModel(self.root/'model.json')
        self.actions[:, 0] = .3  # Collision lies between seed and first pose.
        summary, result = run(self.robot, self.plan(side='left'), self.seed)
        self.assertTrue(any('collision' in e['kind'] for e in summary['events']))

    def test_torso_motion_is_real_joint_motion(self):
        self.actions[:, 16] += .04  # torso Z for gripper profile
        summary, result = run(self.robot, self.plan(side='both'), self.seed)
        self.assertTrue(result['success'].all(), summary)
        np.testing.assert_allclose(result['qpos'][:, 0], .04, atol=.002)

    def test_rejects_wrong_layout(self):
        self.meta['layout'] = {}
        with self.assertRaisesRegex(ValueError, 'layout'):
            self.plan()

    def test_rejects_unmapped_joint(self):
        spec = self.robot.spec.copy()
        spec['joint_groups']['leftarm'] = []
        (self.root/'bad.json').write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, 'partition'):
            RobotModel(self.root/'bad.json')

    def test_rejects_mismatched_start_hardware(self):
        self.start['hardware_config_id'] = 'wrong'
        (self.root/'bad_start.json').write_text(json.dumps(self.start))
        with self.assertRaisesRegex(ValueError, 'matching'):
            self.robot.load_start(self.root/'bad_start.json')

    def test_umi_mapping_and_production_rejection(self):
        import pandas as pd
        from simulation.prepare_umi import prepare
        from simulation.inputs import load_input
        rp = replay_module()
        rows = {f'{c}_cmd_cart_pos': self.actions[:, slice(*self.profile.pose_slices[c])].tolist() for c in COMPONENTS}
        source = self.root/'umi.parquet'
        pd.DataFrame(rows).to_parquet(source)
        output = self.root/'simulation.npz'
        prepare(self.robot, self.root/'start.json', source, output, input_frame='parent', source_hz=10., max_gap=.11)
        actions, meta = load_input(output, self.robot)
        self.assertEqual(meta['mapping'], 'seed-relative: robot0 @ inv(umi0) @ umi(t), no spatial scaling')
        np.testing.assert_allclose(actions[0], self.actions[0], atol=1e-7)
        np.testing.assert_allclose(actions[-1, 0], .05, atol=1e-7)
        with self.assertRaises(rp.ReplayError):
            rp.load_trajectory(output)

    def test_umi_gap_rejected(self):
        import pandas as pd
        from simulation.prepare_umi import prepare
        rows = {f'{c}_cmd_cart_pos': self.actions[:, slice(*self.profile.pose_slices[c])].tolist() for c in COMPONENTS}
        rows['time'] = [0., .1, .2, 2., 2.1, 2.2]
        source = self.root/'gap.parquet'
        pd.DataFrame(rows).to_parquet(source)
        with self.assertRaisesRegex(ValueError, 'gap'):
            prepare(self.robot, self.root/'start.json', source, self.root/'out.npz', input_frame='parent', timestamp_column='time', max_gap=.11)

    def test_fk_has_expected_physical_origins(self):
        self.robot.set_q(np.array([.05, .1, -.2]))
        np.testing.assert_allclose(self.robot.frame_matrix('torso')[:3, 3], [0., 0., .55])
        np.testing.assert_allclose(self.robot.frame_matrix('leftarm')[:3, 3], [.1, .2, .55])
        np.testing.assert_allclose(self.robot.frame_matrix('rightarm')[:3, 3], [-.2, -.2, .55])


if __name__ == '__main__':
    unittest.main()
