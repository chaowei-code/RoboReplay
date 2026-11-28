"""Mink pose IK plus independent trajectory checks; no target modification."""
import json
from pathlib import Path
import importlib.metadata
import mujoco as mj
import mink
import numpy as np
from scipy.spatial.transform import Rotation
from .model import COMPONENTS, sha256


def residual(actual, target):
    return (float(np.linalg.norm(actual[:3, 3]-target[:3, 3])),
            float(Rotation.from_matrix(actual[:3, :3].T @ target[:3, :3]).magnitude()))


def intervals(mask, time, kind, **details):
    edges = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(int))
    return [dict(kind=kind, start_frame=int(a), end_frame=int(b-1),
                 start_s=float(time[a]), end_s=float(time[b-1]), **details)
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def run(robot, plan, seed, *, position_tolerance=.002, rotation_tolerance=.02,
        max_iterations=100, solver='daqp', collision_margin=.005, max_joint_step=.02):
    for value in (position_tolerance, rotation_tolerance, max_joint_step):
        if not np.isfinite(value) or value <= 0:
            raise ValueError('tolerances and max_joint_step must be positive and finite')
    if not np.isfinite(collision_margin) or collision_margin < 0 or max_iterations < 1:
        raise ValueError('invalid collision margin or iteration count')
    model = robot.model
    configuration = mink.Configuration(model, q=seed)
    tasks = [mink.FrameTask(f['name'], f['type'], position_cost=1., orientation_cost=1., lm_damping=1e-3)
             for f in (robot.frames[c] for c in COMPONENTS)]
    active_joints = {n for c in plan.active for n in robot.groups[c]}
    frozen = [int(model.jnt_dofadr[model.joint(n).id]) for n in robot.joint_names if n not in active_joints]
    constraints = [mink.DofFreezingTask(model, frozen)] if frozen else []
    limits = [mink.ConfigurationLimit(model)]
    # Collision avoidance is optional guidance; independent checks below are authoritative.
    if robot.pairs:
        limits.append(mink.CollisionAvoidanceLimit(model, geom_pairs=[([a], [b]) for a, b in robot.pairs],
                      minimum_distance_from_collisions=collision_margin,
                      collision_detection_distance=max(.05, collision_margin*2)))
    n = len(plan.time)
    q = np.empty((n, model.nq))
    errors = np.empty((n, 3, 2))
    actual = np.empty_like(plan.targets)
    success = np.zeros(n, bool)
    iterations = np.zeros(n, int)
    solver_errors = []
    sigma_min = np.empty((n, 3))
    characteristic_length = .3  # metres: rotation rows scaled for dimensionless comparison
    margins = np.full((n, model.njnt), np.nan)
    last_good = seed.copy()
    for i in range(n):
        configuration.update(last_good)
        for task, target in zip(tasks, plan.targets[i]):
            task.set_target(mink.SE3.from_matrix(target))
        for k in range(max_iterations+1):
            robot.set_q(configuration.q)
            actual[i] = [robot.frame_matrix(c) for c in COMPONENTS]
            errors[i] = [residual(a, b) for a, b in zip(actual[i], plan.targets[i])]
            success[i] = bool(np.all(errors[i, :, 0] <= position_tolerance) and np.all(errors[i, :, 1] <= rotation_tolerance))
            iterations[i] = k
            if success[i] or k == max_iterations:
                break
            try:
                velocity = mink.solve_ik(configuration, tasks, 1., solver,
                                         damping=1e-5, limits=limits, constraints=constraints)
                if not np.isfinite(velocity).all():
                    raise ValueError('non-finite IK update')
                # Numerical trust region only, NOT a physical velocity limit.
                velocity *= min(1., .1 / max(float(np.max(np.abs(velocity))), 1e-12))
                configuration.integrate_inplace(velocity, 1.)
            except Exception as exc:
                solver_errors.append({'frame': i, 'type': type(exc).__name__, 'message': str(exc)})
                break
        q[i] = configuration.q
        for c, task in enumerate(tasks):
            jac = task.compute_jacobian(configuration).copy()
            jac[3:] *= characteristic_length
            active_dofs = [int(model.jnt_dofadr[model.joint(name).id]) for name in active_joints]
            singular = np.linalg.svd(jac[:, active_dofs], compute_uv=False) if active_dofs else np.array([])
            sigma_min[i, c] = singular[-1] if len(singular) == 6 else 0.
        for j in range(model.njnt):
            if model.jnt_limited[j]:
                lo, hi = model.jnt_range[j]
                margins[i, j] = min(q[i, robot.qadr[j]]-lo, hi-q[i, robot.qadr[j]])
        if success[i]:
            last_good = q[i].copy()
        if i % 250 == 0:
            print(f'IK {i+1}/{n}: solved={int(success[:i+1].sum())}', flush=True)
    # Differences use nominal execution time, include start-to-first-command edge.
    all_q = np.vstack([seed, q])
    velocity = np.diff(all_q[:, robot.qadr], axis=0)*plan.hz
    acceleration = np.full_like(velocity, np.nan)
    if n > 1:
        acceleration[1:] = np.diff(velocity, axis=0)*plan.hz
    valid_edges = success & np.r_[True, success[:-1]]
    valid_acc = valid_edges & np.r_[False, valid_edges[:-1]]
    events = intervals(~success, plan.time, 'ik_unresolved')
    missing = ['dynamics_controller_not_simulated', 'hand_actuation_and_tool_load_not_verified',
               'preposition_stage_not_included', 'acceleration_at_initial_boundary_not_checked']
    if not robot.spec.get('model_validated', False):
        missing.append('hardware_model_not_independently_validated')
    if not robot.spec.get('collision_coverage', {}).get('complete', False):
        missing.append('collision_geometry_or_pair_coverage_incomplete')
    if not robot.pairs:
        missing.append('no_collision_pairs_configured')
    if not robot.spec.get('asset_manifest_complete', False):
        missing.append('model_dependency_manifest_incomplete')
    for j, name in enumerate(robot.joint_names):
        qi = q[:, robot.qadr[j]]
        if model.jnt_limited[j]:
            lo, hi = model.jnt_range[j]
            events += intervals((qi < lo-1e-8) | (qi > hi+1e-8), plan.time, 'joint_position_limit', joint=name)
        elif name in active_joints:
            missing.append(f'position_limit_unbounded:{name}')
        lim = robot.limits.get(name, {})
        if name not in active_joints:
            continue
        for key, values, valid in [('velocity', velocity[:, j], valid_edges), ('acceleration', acceleration[:, j], valid_acc)]:
            if key not in lim:
                missing.append(f'{key}_limit_missing:{name}')
            else:
                events += intervals(valid & (np.abs(values) > lim[key]), plan.time, f'joint_{key}_limit', joint=name, limit=lim[key])
    # Check all edges including unresolved poses, marking candidates as such.
    distances = np.full((n+1, len(robot.pairs)), np.nan)
    samples = np.zeros(n, int)
    pair_events = []
    for i in range(n+1):
        previous = all_q[max(0, i-1)]
        current = all_q[i]
        steps = max(1, int(np.ceil(np.max(np.abs(current-previous))/max_joint_step)))
        if steps > 10000:
            raise ValueError('collision subdivision exceeds 10000; reject discontinuous trajectory')
        if i:
            samples[i-1] = steps
        for fraction in np.linspace(0., 1., steps+1):
            robot.set_q(previous + fraction*(current-previous))
            for p, (a, b) in enumerate(robot.pairs):
                d = mj.mj_geomDistance(model, robot.data, a, b, max(.1, collision_margin+.01), None)
                distances[i, p] = min(distances[i, p], d) if np.isfinite(distances[i, p]) else d
    for p, (a, b) in enumerate(robot.pairs):
        details = {'geom_a': model.geom(a).name, 'geom_b': model.geom(b).name,
                   'candidate_only': True}
        if distances[0, p] < collision_margin:
            pair_events.append(dict(kind='initial_collision_clearance', start_frame=-1, end_frame=-1,
                                    start_s=0., end_s=0., **details))
        pair_events += intervals(distances[1:, p] < collision_margin, plan.time, 'collision_clearance', **details)
    events += pair_events
    violations = [e for e in events if e['kind'] != 'ik_unresolved']
    status = 'VIOLATION_FOUND' if violations else 'SOLVER_UNRESOLVED' if not success.all() else 'INCOMPLETE' if missing else 'PASS_WITHIN_SCOPE'
    summary = {'schema_version': 1, 'status': status,
               'implementation': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}, 'frames': n, 'solved_frames': int(success.sum()),
               'scope': 'nominal fixed-base kinematic candidate; not proof of production-controller feasibility',
               'coverage_gaps': sorted(set(missing)), 'model': robot.provenance, 'execution': plan.metadata,
               'solver': {'backend': 'mink', 'qp': solver, 'max_iterations': max_iterations,
                          'warm_start': 'last accepted pose', 'fallback': 'none',
                          'position_tolerance_m': position_tolerance, 'rotation_tolerance_rad': rotation_tolerance},
               'collision': {'margin_m': collision_margin, 'max_joint_step_rad_or_m': max_joint_step,
                             'discrete_only': True, 'distances_capped_above_m': max(.1, collision_margin+.01)},
               'jacobian': {'rotation_characteristic_length_m': characteristic_length, 'diagnostic_only': True,
                            'note': 'zero minimum when fewer than six singular values; not a controller singularity flag'},
               'versions': {p: importlib.metadata.version(p) for p in ('mujoco', 'mink', 'numpy', 'scipy')},
               'solver_errors': solver_errors, 'events': events,
               'max_position_residual_m': dict(zip(COMPONENTS, errors[:, :, 0].max(axis=0).tolist())),
               'max_rotation_residual_rad': dict(zip(COMPONENTS, errors[:, :, 1].max(axis=0).tolist()))}
    arrays = dict(qpos=q, initial_qpos=seed, time=plan.time, phase=plan.phase,
                  prepared_frame=plan.prepared_frame, actions=plan.actions, targets=plan.targets,
                  actual=actual, success=success, iterations=iterations, errors=errors,
                  joint_velocity=velocity, joint_acceleration=acceleration,
                  velocity_valid=valid_edges, acceleration_valid=valid_acc,
                  collision_distance=distances, collision_subdivisions=samples,
                  joint_names=np.asarray(robot.joint_names), joint_limit_margin=margins,
                  jacobian_sigma_min=sigma_min)
    return summary, arrays


def save(output, summary, arrays):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/'result.npz', **arrays)
    (output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    lines = ['# Offline replay preflight', '', f"Status: **{summary['status']}**", '', summary['scope'], '',
             f"IK: {summary['solved_frames']}/{summary['frames']}", '', '## Coverage gaps', '']
    lines += [f'- {x}' for x in summary['coverage_gaps']]
    lines += ['', '## Events', '', '|Kind|Start s|End s|Detail|', '|---|---:|---:|---|']
    lines += [f"|{e['kind']}|{e['start_s']:.4f}|{e['end_s']:.4f}|{e.get('joint', e.get('geom_a', ''))}|" for e in summary['events']]
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
