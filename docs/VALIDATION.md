# Consolidation validation — 2026-11-14

This record concerns the repository handoff, not a new motion experiment.

| Check | Result |
| --- | --- |
| Local CPU unittest suite | 29 discovered: 27 passed, 2 provisioned-runtime tests skipped |
| Provisioned runtime: frozen A1 bundle | Passed read-only SHA-256 checks for actor, critic, world model and runner configuration |
| Provisioned runtime: real patched goal construction | Passed 670D shape, reference-only translation sensitivity, shared-translation invariance and 640D rejection |
| Real generation dependency imports | Passed on CPU in the provisioned generation environment |
| A1 patch reconstruction | All five patched files match the actual research A1 source byte-for-byte |
| Upstream source provenance | Python files in the four provisioned upstream trees match the pinned source trees |
| Editable package installation | Passed in a temporary environment using existing system packages; no clean dependency-resolution claim |
| Installed CLI | Mock refusal returns `refused`; no simulation executed |

The 29 unique tests passed across the local and provisioned environments. An earlier attempt to run the entire suite in the existing tracking environment failed only at the JSON-schema test because `jsonschema` is absent there. That test passes locally. The existing server environment was not modified; the two runtime-specific tests were subsequently run separately and passed.

No training, GPU rollout, checkpoint modification or GPU-job interruption was performed. A fresh installation of the complete robotics environments and the consolidated multi-process GPU pipeline have **not** been validated end-to-end. Historical physical results are documented separately in PROJECT_STATUS.md; they are not a substitute for a new integration smoke test.

For CPU reproduction use the README commands. For real-source tests use the explicit CPU-only commands in REPRODUCIBILITY.md. The checkpoint, SMPL-X, generation asset and UMR correspondence hashes are recorded under configs/.
