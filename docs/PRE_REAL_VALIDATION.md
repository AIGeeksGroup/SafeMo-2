# Pre-real validation boundary

The isolated `robotics-integration/pre-real-validation-20261114` branch adds **offline-only** checks. It contains no Unitree SDK, DDS transport, motor publisher, network controller or automatic deployment.

A1-60k consumes **738 float32 values**: 68D generalized-coordinate state plus the full 670D motion goal. The 68D state includes world root height, body-frame gravity, linear/angular velocity, absolute joint positions and joint velocities. History length is one. The raw simulator `actor` observation group is instead 95D proprio and is **not** the sensor input used by this checkpoint. Never pad, truncate or replace these contracts.

The official runner only automatically exports `proprio` policies. This checkpoint uses `rep_state`, so a 670D goal fix alone does not establish deployability. An actor-only TorchScript/ONNX export must be distinguished from a validated hardware state estimator, goal builder and control loop.

`src/safemo2/deployment/actor_contract.py` rejects incompatible inputs and outputs. `offline_guard.py` implements a transport-free state machine for explicit position/velocity/action limits, target slew limiting, gradual startup and shutdown, stale observations, a polling watchdog, invalid values and latched software stops. Limits and timing must be supplied explicitly; unit tests use synthetic two-joint fixtures, **not G1 safety thresholds**.

A fault returns **no target**. That behavior is a software routing decision, not a physical emergency stop, damping command or promise that the robot stays upright. An independent watchdog and hardware-approved fault/shutdown behavior remain necessary. This guard is not enabled inside the frozen benchmark and does not change its reward, action scaling, reset or success thresholds.

Run offline checks:

```bash
python -m pip install -e '.[test]'
python -m unittest discover -s tests -v
```

The experiment's local `reproduce.sh` defaults to CPU tests. GPU reproduction requires an explicit new output directory, provisioned dependencies, authorized motion/checkpoint assets and an unoccupied GPU. Recorded limits are simulation parameters; exact hardware revision, firmware, control mode, joint mapping, physical stop procedure and state estimator must be confirmed before hardware preflight. No hardware GO is implied by this code.

## New evidence (2026-11-14)

The fixed 5-reference × 3-seed simulation completed 15/15 references and passed 15/15 unchanged strict tracking checks, with zero original fall-proxy events. Total usage was 0.3171 A800 GPU-hours, including one failed cold-start attempt. This is a small existing-reference test, not generalization or safety certification.

Across 7,305 recorded observations, serialized TorchScript matched the CPU PyTorch actor exactly; CPU versus recorded GPU max action difference was 6.68e-6. ONNX ReferenceEvaluator checked 16 observations with max difference 3.34e-6. Neither result validates the robot's target runtime or state estimation.

Overall **NO-GO for real G1 control**: reset clipping remains (up to 0.192 rad), initial reference cursor alignment differs, hardware information is incomplete, and `rep_state` needs a validated real estimator. The existing slow-turn Gated reference travels 11.24 m in 9.74 s; a waving reference includes about 183 degrees of root rotation. The standing reference is arms-out/T-pose, not the OEM neutral pose. Prompt labels and tracking success are insufficient to approve these motions.

Tests: 44 local CPU passes plus 2 provisioned-runtime CPU passes (46 unique tests). Frozen weights and original source files were preserved. No hardware connection, new training or unrelated GPU process modification occurred.
