# RoboReplay

Offline robot-motion replay and feasibility-preflight architecture.

This repository contains generic simulation interfaces, a fixed-base kinematic
solver, diagnostics and synthetic tests. It contains no hardware calibration
matrices, private recordings, internal experiment reports or robot command
transport. A simulation result is not authorization or proof of real-robot safety.

## Architecture

```text
Explicit Cartesian pose input / synthetic demonstration
  -> offline trajectory contract
  -> initial-state alignment + transition/return plan
  -> constrained Mink IK on a MuJoCo model
  -> independent residual / joint / collision diagnostics
  -> saved results + viewer / video
```

- `replay/udas_replay.py`: small standalone offline action contract; no hardware connection.
- `replay/simulation/model.py`: explicit model, frame, joint and limit mapping.
- `replay/simulation/execution_plan.py`: deterministic offline execution plan.
- `replay/simulation/preflight.py`: IK, residuals, joint dynamics demand and collision checks.
- `replay/simulation/prepare_umi.py`: explicit seed-relative Cartesian motion transfer.
- `replay/simulation/galaxea.py`: GMR Galaxea R1 Pro asset adapter and synthetic demonstration.
- `replay/simulation/viewer.py`: kinematic playback and video export.

## Installation

Use Python 3.10+ and install `pip install -r requirements.txt` in an isolated environment.
MuJoCo/Mink versions are pinned to the versions used for implementation.

Obtain compatible GMR assets separately. Robot meshes and third-party model files
are not redistributed here; their original licenses and notices apply.

## Synthetic wheeled-robot demonstration

```bash
python replay/simulate_replay.py setup-galaxea --gmr-root /path/to/GMR --output data/r1pro/model
python replay/simulate_replay.py preflight --model data/r1pro/model/model.json --start data/r1pro/model/start.json --trajectory data/r1pro/model/demo_trajectory.npz --side both --output data/r1pro/run
python replay/simulate_replay.py play --model data/r1pro/model/model.json --result data/r1pro/run
```

The chassis is fixed; torso and arms move. The demonstration is generated from
model FK, not recorded human or robot data. On macOS use the environment's
`mjpython` for an interactive window. Space pauses; arrows step; N/P jump to events.
Use `play --video outputs/demo.mp4` for video export (create the parent directory first).

## Explicit input mapping

`prepare-umi` accepts Parquet columns `torso_cmd_cart_pos`,
`leftarm_cmd_cart_pos`, `rightarm_cmd_cart_pos`, each `[xyz metres, rotvec radians]`.
Declare `--input-frame parent` or `global`, and either a timestamp column in seconds
or `--source-hz`. Mapping is `robot0 @ inv(input0) @ input(t)`; it is not calibration.
The torso defaults to hold; use `--torso-mode relative` explicitly for torso motion.
No spatial scaling is applied. Gripper motion is not implemented.

```bash
python replay/simulate_replay.py prepare-umi --model data/r1pro/model/model.json --start data/r1pro/model/start.json --input /private/path/segment.parquet --input-frame parent --source-hz 30 --output data/input.npz
```

## Result boundaries

Exit codes: 0 scope passed; 1 input/runtime error; 2 candidate violation; 3 solver
unresolved; 4 incomplete coverage. Read `summary.json` and `REPORT.md`.

Current checks are kinematic, not actuator/controller dynamics. Missing acceleration
limits, unverified model calibration and incomplete collision coverage remain explicit.
The R1 adapter checks cross-arm and arm-floor pairs only. Gripper fingers, full
self-collision and environment geometry require further work. Discrete collision
subdivision is not continuous collision certification. IK failure is not proof
that no solution exists. The current coverage generally yields code 4 even when
all IK targets are reached.

## Tests

```bash
python -m unittest discover -s replay -p test_simulation_preflight.py -v
```

See [publication boundary](docs/PUBLICATION_BOUNDARY.md) before adding files.
