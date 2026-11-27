# Metadata-driven Pi0.5 client update

Overlay these five Python modules onto the existing `ssongzoe/lerobot_client_zmq` checkout. Keep the other modules unchanged. The JSON in `examples/bobbin_info.json` is a minimal feature-schema extract of the supplied dataset metadata, not a complete LeRobot dataset info file.

From the existing repository root, after checking `git status`:

```bash
unzip -o ~/Downloads/lerobot_client_zmq_schema_update.zip -d .
python -m unittest discover -s tests -p 'test_*schema.py' -v
git diff --stat
```

Use `--backend=pi05 --meta_path=examples/bobbin_info.json --fps=30 --aggregate_fn_name=latest_only` with the original collection camera and robot configuration, and the actual server address. Required RB-Y1 configuration: `action_mode=wholebody`, `use_torso`, `use_right_arm`, `use_left_arm`, `use_head`, `use_gripper`, `use_mobile_base` all true. The driver must support the whole-body action mode (the `feature/wholebody-teleoperation` source branch was inspected). Keep `interpolation_multiplier=1` and `return_to_initial_position=false` for initial trials. Inspect server response and verify control mode, units, camera layout/color and metadata match the exact served checkpoint before enabling motion. Do not use a dummy or unrelated schema on a physical robot.

Legacy Pi0.5 and GR00T use 16D when no metadata is supplied. Metadata mode supports the existing three-camera Pi0.5 ZMQ protocol (front/left/right) and dynamic ordered numeric state/action features; it does not generalize camera count or model protocol. Combined actions must have exact physical dimension; raw padded 32D replies are rejected. Robot action features must match exactly; additional observation features are permitted. Mobile-only hold is called on starvation/stop after a sent action (not a guarantee of emergency stop). Hardware behavior, the installed driver, and actual server/CLI integration must be checked locally. No automatic server-schema handshake was added.

Local checks: compilation and 11 offline tests passed using the real updated modules with stand-ins for unavailable LeRobot/hardware and unchanged dependencies (the GR00T parse logic was reproduced from inspected source). No live robot or ZMQ server was tested.
