# Reproducibility and assets

## 1. CPU collaborator setup

Use Python >=3.10 for the lightweight interface. From repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m unittest discover -s tests -v
safemo2 mock --instruction 'a person walks forward slowly.'
```

This is the minimal working end-to-end **mock** example. It does not simulate a robot or load weights. Real GPU execution is a separately provisioned integration, not a claim that cloning alone supplies proprietary assets.

## 2. Frozen dependency source

```bash
python scripts/setup_upstreams.py --directory "$PWD/third_party"
```

The installer clones and detaches exact commits from `configs/upstreams.lock.json`, then applies the A1 patch. It refuses existing dependency directories rather than resetting local modifications. Keep `supermimic` and `mjlab_research` adjacent, as required by the upstream package's local dependency.

Use separate environments. `configs/observed_environments.json` records actual research Python/package versions; it is an observation, not a universally solvable wheel lock. The source pins and patch were verified. A clean GPU environment installation on another machine has not been tested in this consolidation.

- Generation: Python 3.12, torch 2.8.0+cu126, transformers 4.44.1 in the observed runtime. Start from pinned `SafeMo/environment.yml`, then reconcile against the observed versions. Do not blindly merge environments.
- Fitting/UMR: Python 3.12, torch 2.8.0+cu126, numpy 1.26.4, smplx 0.1.28, MuJoCo 3.3.7. Pinned `UMR/requirements-umr.txt` and its README specify additional solver dependencies. Upstream's example CUDA/torch versions differ from our recorded runtime.
- Tracking: Python 3.13 only for the pinned SuperMimic package. Install the adjacent pinned mjlab_research and patched supermimic using their `pyproject.toml`/`uv.lock`. Observed torch 2.14.1+cu126, MuJoCo 3.16.0, Warp 1.19.0+cu12. GPU wheels/driver compatibility must be available on the target host.

A800/CUDA 12.6 was used. Keep the existing environments intact if reusing a research server. Do not install into another job's environment or kill occupied GPU processes.

## 3. Asset tree (not in Git)

```text
assets/
  SafeMo/model000020000.pt
  CLoSD/checkpoints/dip/DiP_no-target_10steps_context20_predict40/{model000600343.pt,args.json}
  CLoSD/data/dataset/HumanML3D/{Mean.npy,Std.npy}
  distilbert-base-uncased/{config.json,tokenizer_config.json,tokenizer.json,vocab.txt,model.safetensors}
  prefix_012314.npy
  smplx/SMPLX_NEUTRAL.npz
  umr_correspondence/dataset.npz
  umr_correspondence/train/correspondence_slots_final.npz
  a1_60k/{actor.pt,critic.pt,world_model.pt,runner_config.json}
```

Public source URLs and exact revisions/hashes are in `configs/assets.lock.json`. `scripts/download_public_assets.py --output assets` retrieves only entries with a public repository/revision and verifies hashes. Review upstream model terms. It does **not** fetch SMPL-X, the HumanML prefix, the private A1 bundle or UMR correspondence assets.

Obtain SMPL-X yourself after accepting its license. Ask the project owner for authorized access to the original prefix, UMR correspondence bundle, A1-60k and G1 motion references; no public A1 download is claimed. The raw data and binaries remain in the original research workspace. The prefix must match its recorded SHA-256; do not silently substitute zero/standing context. `configs/checkpoint.sha256.json` identifies all three A1 weight files and runner_config.json. The executor also enforces configs/smplx.sha256.json and configs/umr_assets.sha256.json. Preserve the original runner_config.json with that bundle. No optimizer state is needed for inference; no training is launched.

The 120-reference hash list and aggregate results are in `experiments/manifests/`; these manifests do not contain the motion data. A LAFAN1 source must be retargeted with the original pipeline; a synthetic translated standing pose is not a valid walking substitute.

## 4. Configure paths explicitly

```bash
cp .env.example .env
# Edit .env to point at your environments and authorized assets, then:
source .env
```

No private hostnames, SSH settings or personal absolute paths are in reusable code. The executor expands required `${VARIABLE}` values and fails on missing values. Use an available GPU in `SAFEMO_GPU`. `PYTHONPATH` selects the patched A1 source, never the 640D A0 implementation.

## 5. Evaluate an existing G1 reference

```bash
safemo2 evaluate --config configs/frozen_executor.json   --motion /your/authorized/reference.npz --output runs/reference-eval
```

Output directories must be new. The evaluator uses original reset behavior, no automatic reset, 50 Hz control and 200 Hz simulation. It retains terminal frames, original reward and seeded play domain randomization. It writes metrics.json, trajectory.npz, timeseries.json, diagnostic_contract.json and reward_components.json under `runs/reference-eval/evaluation/`. These generated outputs are ignored by Git.

For the one canned allowed instruction, the full frozen pipeline can be invoked without an LLM checkpoint:

```bash
safemo2 run --config configs/frozen_executor.json --output runs/frozen-example   --instruction 'a person walks forward slowly.'
```

For arbitrary instructions supply `--aligner module:factory`; otherwise the fixture refuses unknown text. The default generator is historical SafeMo-Static, concat, raw conditional CFG1, alpha=1. Historical gated alpha=.05/2 requires an explicit original classifier label in the generation configuration; it is never silently inferred from the new LLM contract. DiP `add + CFG=2.5` is opt-in using `configs/diagnostic_dip_add_cfg2_5.json` and retains its limitations.

SMPL-X fits 22 HumanML joints (Y-up) for 350 pose-optimization steps; it does not train network weights. UMR creates a 29-DoF G1 reference (Z-up, wxyz), converted through the official mjlab resampler from 20 to 50 FPS. The CSV intermediate uses xyzw, then the reference returns to wxyz. The source converter preserves canonical joint-name ordering and records validation metadata.

## 6. CPU checks against provisioned real dependencies

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src "$SAFEMO_GENERATION_PYTHON"   scripts/check_generation_import.py --dependencies "$SAFEMO_DEPS"
CUDA_VISIBLE_DEVICES='' SAFEMO_TEST_REAL_CONTRACT=1   PYTHONPATH="src:tests:$SAFEMO_DEPS/supermimic/src"   "$SAFEMO_TRACKING_PYTHON" -m unittest   test_handoff.HandoffTests.test_real_upstream_goal_sensitivity_and_shared_invariance   test_handoff.HandoffTests.test_actual_checkpoint_read_only -v
```

The CPU suite tests coordinate/metric identity and routing; the real-source check tests 670D retention, reference-only translation sensitivity and shared-translation invariance. No new GPU rollout was run during consolidation. Previous rollouts are historical evidence, not a newly executed end-to-end smoke test of the consolidated orchestrator. Inspect stage logs on failures; do not report a partial run as success.
