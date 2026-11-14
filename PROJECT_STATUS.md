# Project status — 2026-11-14

## Frozen robotics baseline

- SuperMimic A1 keeps 30D relative root-position window features; actor goal = 670D (580 joint features + 30 relative positions + 60 relative orientations).
- Chosen checkpoint: A1-60k. Training ran to 71,419 iterations, consuming 3.5000167 A800 GPU-hours. The 60k checkpoint itself was reached at approximately 2.9794 GPU-hours.
- Training dataset: 139 valid references; original A1 reward (root weight 0.5, std 0.3), seed 42. The original reset and its joint clipping are retained.
- Full 120-motion generated benchmark: 90/120 = 75.0% strict success, global MPJPE 13.58 cm, completion 119/120. LAFAN1: 5/5 strict success.
- The 120 generated references were in training. These numbers do not demonstrate held-out generalization, semantic safety or embodied harm reduction.

Strict success requires full completion, synchronized global MPJPE < 0.15 m and no height/tilt fall proxy. A fall proxy is not a confirmed physical fall. Global, root-relative and per-frame-aligned errors are distinct metrics; do not interchange them.

## Generation investigation — closed

The historical DiP execution used `emb_policy=concat`, while the verified native DiP checkpoint expects `add`. Correcting this reduces abnormal root translation but can also suppress intended actions. SafeMo checkpoint training configuration is not proven solely by public training source; do not extend the DiP finding to all released SafeMo weights.

The final paired CFG sweep completed 96 samples: 24 prompts × 3 CFG × one seed, plus eight prompts × 3 CFG × a second seed. Scales 0.5, 1.0, 2.5 used matched diffusion noise. Actual generation allocation wall time including preflight = 0.0278821 A800 GPU-hours.

`add + CFG=2.5` is a **PARTIAL** candidate for screened motions, not a replacement for the frozen historical default. Waving/turning/squatting improved in some samples; stopping after two steps, clapping, stationary instructions, dancing and lateral motion remain unreliable. Less displacement is not automatically better semantics or safety.

Six selected new references passed through SMPL-X → UMR → frozen A1-60k: 3/6 strict successes; global MPJPE 14.82 cm, root-relative MPJPE 5.01 cm. Two waving references failed global tracking. Squatting triggered the tilt proxy; 55/56 triggered frames also had a strongly tilted reference. Keep the strict failure, but do not label it a confirmed fall. Separate physical-stage accounting = 0.188993 A800 GPU-hours. This selected subset is not an unbiased estimate of all prompts.

## Scope for the LLM collaborator

Develop preference alignment on the LLM only. Return the four-field interface, then use the frozen executor for downstream measurements. A valid response schema does not establish harmlessness; rewrites require semantic evaluation. Refusal has no motion output. Do not assign a favorable physical score to refusal or motion collapse without accounting for utility.

No further DiP configuration sweep, 120-motion regeneration, Safety RL, motion-generator training or controller retraining is initiated by this repository. Original checkpoints, experiments and uncommitted source work remain preserved outside this clean handoff.
