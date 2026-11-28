"""Offline fixed-base replay model checks, feasibility analysis, and playback."""
import argparse
import json
from pathlib import Path
import numpy as np
from .model import RobotModel, sha256
from .execution_plan import build_plan, replay_module


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    setup = sub.add_parser('setup-galaxea')
    setup.add_argument('--gmr-root', required=True, type=Path)
    setup.add_argument('--output', required=True, type=Path)
    for name in ('validate-model', 'preflight', 'play', 'prepare-umi'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--model', required=True, type=Path)
        if name != 'play':
            cmd.add_argument('--start', required=True, type=Path)
        if name == 'prepare-umi':
            cmd.add_argument('--input', required=True, type=Path)
            cmd.add_argument('--output', required=True, type=Path)
            cmd.add_argument('--input-frame', required=True, choices=('parent', 'global'))
            clock = cmd.add_mutually_exclusive_group(required=True)
            clock.add_argument('--source-hz', type=float)
            clock.add_argument('--timestamp-column')
            cmd.add_argument('--target-hz', type=float, default=30.)
            cmd.add_argument('--speed', type=float, default=1.)
            cmd.add_argument('--torso-mode', choices=('hold', 'relative'), default='hold')
            cmd.add_argument('--max-gap', type=float, default=.1)
        if name == 'preflight':
            cmd.add_argument('--trajectory', required=True, type=Path)
            cmd.add_argument('--output', required=True, type=Path)
            cmd.add_argument('--side', choices=('left', 'right', 'arms', 'torso', 'both'), default='arms')
            cmd.add_argument('--replay-torso', action='store_true')
            cmd.add_argument('--transition-time', type=float, default=0.)
            cmd.add_argument('--return-time', type=float, default=0.)
            cmd.add_argument('--torso-z-align', choices=('live', 'recorded'), default='recorded')
            cmd.add_argument('--position-tolerance', type=float, default=.002)
            cmd.add_argument('--rotation-tolerance', type=float, default=.02)
            cmd.add_argument('--max-iterations', type=int, default=100)
            cmd.add_argument('--solver', default='daqp')
            cmd.add_argument('--collision-margin', type=float, default=.005)
            cmd.add_argument('--max-joint-step', type=float, default=.02)
        if name == 'play':
            cmd.add_argument('--result', required=True, type=Path)
            cmd.add_argument('--speed', type=float, default=1.)
            cmd.add_argument('--video', type=Path)
    args = p.parse_args(argv)
    try:
        if args.command == 'setup-galaxea':
            from .galaxea import setup
            setup(args.gmr_root, args.output)
            return 0
        robot = RobotModel(args.model)
        if args.command == 'play':
            from .viewer import play
            summary = json.loads((args.result/'summary.json').read_text())
            if robot.provenance != summary['model']:
                raise ValueError('model or declared dependencies changed since preflight')
            with np.load(args.result/'result.npz', allow_pickle=False) as z:
                arrays = dict(z)
            play(robot, arrays, summary, args.speed, args.video)
            return 0
        seed, start = robot.load_start(args.start)
        if args.command == 'prepare-umi':
            from .prepare_umi import prepare
            meta = prepare(robot, args.start, args.input, args.output, input_frame=args.input_frame,
                           source_hz=args.source_hz, timestamp_column=args.timestamp_column,
                           target_hz=args.target_hz, speed=args.speed, torso_mode=args.torso_mode, max_gap=args.max_gap)
            print(f"Prepared {meta['frame_count']} simulation-only frames: {args.output}")
            return 0
        if args.command == 'validate-model':
            print(json.dumps({'model': robot.provenance, 'joint_names': robot.joint_names,
                              'frames_world': {c: robot.frame_matrix(c).tolist() for c in robot.frames},
                              'status': 'STRUCTURE_VALID_ONLY',
                              'limitation': 'Compare these FK poses against independently measured/model FK before declaring hardware validation.'}, indent=2))
            return 0
        if args.output.exists():
            raise ValueError('output directory already exists; choose a new run directory')
        from .inputs import load_input
        actions, metadata = load_input(args.trajectory, robot)
        if metadata.get('start_sha256') and metadata['start_sha256'] != sha256(args.start):
            raise ValueError('seed-relative trajectory start state changed; prepare again')
        if metadata.get('model_spec_sha256') and metadata['model_spec_sha256'] != robot.provenance['spec_sha256']:
            raise ValueError('seed-relative trajectory model spec changed; prepare again')
        plan = build_plan(actions, metadata, robot, start, side=args.side, replay_torso=args.replay_torso,
                          transition=args.transition_time, return_time=args.return_time,
                          torso_z_align=args.torso_z_align)
        plan.metadata['input'] = {'path': str(args.trajectory.resolve()), 'sha256': sha256(args.trajectory),
                                  'start_path': str(args.start.resolve()), 'start_sha256': sha256(args.start),
                                  'start_record': start}
        from .preflight import run, save
        summary, arrays = run(robot, plan, seed, position_tolerance=args.position_tolerance,
                              rotation_tolerance=args.rotation_tolerance, max_iterations=args.max_iterations,
                              solver=args.solver, collision_margin=args.collision_margin,
                              max_joint_step=args.max_joint_step)
        save(args.output, summary, arrays)
        print(f"{summary['status']}: {summary['solved_frames']}/{summary['frames']} IK frames; {args.output/'REPORT.md'}")
        return {'PASS_WITHIN_SCOPE': 0, 'VIOLATION_FOUND': 2, 'SOLVER_UNRESOLVED': 3, 'INCOMPLETE': 4}[summary['status']]
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        p.exit(1, f'Error: {exc}\n')
