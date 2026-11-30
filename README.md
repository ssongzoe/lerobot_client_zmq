# LeRobot ZMQ Client

Asynchronous ZMQ inference client for LeRobot 0.7.x.

This project supports remote policy inference with RB-Y1 robots using
Pi0.5, GR00T N1.6, and extensible policy adapters.

## Requirements

Tested development environment:

- Python 3.12
- LeRobot 0.7.1
- lerobot-robot-rby1 0.3.1
- PyTorch
- NumPy
- PyZMQ
- MsgPack

The RB-Y1 robot plugin must be installed separately.

## Installation

Use an existing LeRobot environment.

```bash
cd ~/project/lerobot070/lerobot_client_zmq

uv pip install -e . --no-deps
```

## Rollout

### Dataset metadata (Pi0.5)

Use `--meta_path` to specify the LeRobot `meta/info.json` from the dataset
used to train the served policy. The client reads the ordered
`observation.state` and `action` feature names, FPS, and camera shapes
from this file. The full dataset (videos and Parquet files) is not required.

For a dataset hosted on Hugging Face, download only its metadata file
(replace `ORG/DATASET` with the training dataset repository):

```bash
hf download ORG/DATASET meta/info.json --repo-type dataset --local-dir ./policy_metadata
```

Use `--meta_path=./policy_metadata/meta/info.json` when running the client.
If you already have the dataset locally, point directly to its `meta/info.json`.

The supplied [examples/bobbin_info.json](examples/bobbin_info.json) is a
minimal metadata extract for the RB-Y1 whole-body bobbin policy:

| Feature | Shape |
| --- | --- |
| Observation state | 24 |
| Action | 31 |
| Front RGB | 480 × 640 × 3 |
| Left wrist RGB | 640 × 480 × 3 |
| Right wrist RGB | 640 × 480 × 3 |
| FPS | 30 |

Use metadata matching the exact served policy and robot configuration.
Metadata mode currently supports Pi0.5 with three cameras (`front`,
`left`, `right`). The configured FPS and camera shapes must match the
metadata. The server must return actions in the physical feature order
and dimension (31D for the bobbin example, not padded 32D).
There is no automatic server-schema handshake.

### Pi0.5 whole-body example (RB-Y1)

Run from the repository root with a whole-body-capable RB-Y1 driver
and the same camera configuration used for data collection. Replace
`ROBOT_IP` and the policy server address with your own endpoints.

```bash
python -m lerobot_client_zmq.rollout \
  --robot.type=rby1 \
  --robot.address=ROBOT_IP:50051 \
  --robot.action_mode=wholebody \
  --robot.use_torso=true \
  --robot.use_head=true \
  --robot.use_mobile_base=true \
  --robot.use_right_arm=true \
  --robot.use_left_arm=true \
  --robot.use_gripper=true \
  --backend=pi05 \
  --meta_path=examples/bobbin_info.json \
  --server_address=192.168.0.3:5566
```

Set `--task="..."` if the served policy requires a client-provided prompt.
Initial-position return is not supported in metadata mode. Before enabling
motion, verify the action order, control mode, units, camera layout, and
metadata against the served checkpoint.

### Legacy 16D joint-control example

Omitting `--meta_path` retains the original dual-arm joint/gripper
protocol (16D state and 16D action).

```bash
python -m lerobot_client_zmq.rollout \
  --robot.type=rby1 \
  --robot.address=ROBOT_IP:50051 \
  --robot.model=m \
  --robot.version=1.3 \
  --backend=pi05 \
  --server_address=192.168.0.3:5566 \
  --task="Sort the flowers by color."
```

GR00T N1.6 uses `--backend=groot_n16` with the legacy protocol.
`--meta_path` is not currently supported for GR00T.

The production rollout requires the robot's configured cameras
and grippers to be available.

## Control Configuration

Default settings:

```text
fps                         30
chunk_size_threshold        0.5
aggregate_fn_name           weighted_average
guard_steps                 5
interpolation_multiplier    1
return_to_initial_position  false
```

### Action Chunk Aggregation

The client uses timestep-based action chunk aggregation.

Default aggregation:

```python
action = 0.3 * old_action + 0.7 * new_action
```


## Logs

JSONL rollout logging is disabled in the current client.
