# P0/P1 offline validation

This work does not train a tracker, modify checkpoints, connect to a robot, or send motor commands. Hardware status remains NO-GO. Simulator evidence is not real-state validation.

## P0: observation boundary

`state_replay.py` builds the 68D state and 670D goal independently in NumPy. The complete actor input is 738D float32, not 670D. `replay_state_reset.py` and `replay_goal.py` compare this construction with recorded simulator inputs. The frozen actor export already includes its trained observation and goal normalizers: do not fit another normalizer or normalize these inputs twice.

`replay_packets.py` accepts local JSONL files only. Every packet declares `schema=safemo2.offline_state.v1`, `units=SI`, `world_frame=registered_z_up`, a monotonic `timestamp_s`, `reference_cursor`, `motor_q`, `motor_dq`, `imu_gyroscope_rad_s`, and `estimator`. The estimator supplies its own timestamp, world root position, world linear velocity and body-to-world `root_quaternion_wxyz`. All timestamps must share one clock. Maximum estimator skew is an explicit command-line argument.

The calibration JSON specifies the exact 29 policy joint names, 29 unique motor indices, signs, position offsets in radians, and a proper 3x3 `imu_to_root_rotation`. There is deliberately no default hardware mapping. Motor position maps as sign*q+offset; velocity maps as sign*dq. Gyro rad/s rotates from IMU to root, then world for the state builder. IMU quaternion alone does not establish the registered world/root frame. Acceleration must not be substituted for velocity, and missing root height/velocity must not become zero.

The vendored Unitree HG LowState IDL includes 35 motor slots and IMU fields; position and linear_velocity are commented out. It cannot by itself provide the full A1 state. Exact hardware revision, motor mapping, IMU extrinsic, estimator, frame registration, latency and calibration provenance still require real evidence. Synthetic packet fixtures are explicitly labeled and cannot close that gate.

Example (all paths local; no robot transport):

```sh
PYTHONPATH=src python scripts/pre_real/replay_packets.py \
  --packets packets.jsonl --calibration calibration.json \
  --reference reference.npz --max-estimator-skew-s 0.002 \
  --output new_actor_inputs.npz
```

The skew in this example is illustrative, not an approved hardware timing limit. The tool refuses existing outputs, stale/reordered timestamps, estimator skew, wrong reference FPS/order, missing measurements, invalid quaternions and incompatible calibration. It does not perform motor inference or publish actions.

## P1: reset consistency

The frozen simulator uses `soft_joint_pos_limit_factor=0.9`; `_write_reference_state_to_sim` clips reference positions against those limits. Recorded clipping is exactly reproduced by `midpoint + 0.9*(hard_limit-midpoint)`. UMR-to-G1 initial joint positions match exactly for the four generated references. Thus the initial 0.192-rad discrepancy is a reference/soft-limit feasibility mismatch, not initial-frame resampling error.

`reset_admission` is an offline admission gate. It rejects out-of-soft-limit references, mismatched initial joint states/velocities and mismatched physical/reference frame indices. It does not alter limits, modify references, or silently clip. Rejected references require explicit feasible-reference work before hardware admission.

An isolated evaluation-only experiment sets the command cursor back to frame zero immediately after reset and refreshes observations. It leaves physical reset, reference files, soft limits, reward, checkpoint and seed untouched. This repairs clock alignment only; it cannot repair out-of-soft-limit initial poses. The change is not enabled in production or the original benchmark. The existing 15 rollouts are the paired baseline; the same 5 references x 3 seeds are used for regression. Quantitative results must determine whether the candidate should be retained.

The 11.24-m slow-turn path is a separate generation-semantic issue, not attributed to reset clipping.

The four generated references have numerically soft-limit-feasible frames later in the clip (first at frames 29–31), but soft-limit violations recur in 32.8–80.7% of their frames. This is a joint-range check only, not a proof of dynamic infeasibility. Automatically trimming the first 0.6 seconds would change the requested motion and would not establish contact, startup or full-motion feasibility; no such trimming was applied.

## Paired regression result

The isolated clock candidate completed 15/15 trials with 15/15 strict successes and zero fall-proxy events. Initial physical state matched the paired baseline exactly in all 15 trials. Mean synchronized global MPJPE increased from 8.304 cm to 8.659 cm; the worst per-trial increase was 1.751 cm. Thus preserving binary success is not equivalent to improving tracking, and the candidate patch is **not promoted** to the default evaluator. The physical initial clipping remains unchanged. The offline admission gate rejects all 12 generated-motion startup states after cursor alignment; only the three stationary-reference cases satisfy the joint/cursor gate, which is not hardware approval.

P0 is **BLOCKED for real-state validation**, with its offline interface tests passing. P1 is **PARTIAL**: source identified, rejection gate implemented, clock candidate tested but not adopted, feasible-reference initialization unresolved. This run used 0.2640 A800 GPU-hours; combined with the prior pre-real validation, cumulative use is 0.5812 GPU-hours. Checkpoint hashes remained unchanged. The 56 local CPU tests passed; two existing tests were skipped because their provisioned simulator runtime is unavailable locally.
