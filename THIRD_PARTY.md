# Third-party provenance

- **SafeMo**: https://github.com/AIGeeksGroup/SafeMo.git at `f6141b04d1eb6d8c4a30c0415a3714826099d119`. License: NO ROOT LICENSE FOUND; fetch upstream, do not redistribute.
- **UMR**: https://github.com/hanyang9/UMR.git at `d1cdaedaf67a827198da71c5fa831f48b2e51f91`. License: MIT.
- **supermimic**: https://github.com/HybridRobotics/supermimic.git at `abc124c1bd5976341034668af3d12c087f2f1f55`. License: Apache-2.0.
- **mjlab_research**: https://github.com/HybridRobotics/mjlab_research.git at `dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd`. License: Apache-2.0.

Upstream repositories are fetched by `scripts/setup_upstreams.py`, never copied wholesale into this Git repository. All remote runtime Python files in these four upstream trees were hash-compared with the local pinned source and matched. The frozen execution uses the isolated SuperMimic A1 patch instead of the unmodified upstream actor.

`patches/supermimic-a1.patch` changes five files: representations.py, root_conditioning.py, tasks/env_cfgs.py, utils/tracking_reward.py and runners/exporter.py. Applying it reproduces the actual isolated research source byte-for-byte. Its historical reward switch contains A2 for provenance, but the handoff executor forces `SAFEMO_ROOT_REWARD=A1`; A2 is not a supported handoff configuration. The patch retains Apache-2.0 attribution and license in `licenses/`.

SafeMo has no root license file in the inspected commit. Public availability is not permission to relicense it. Only integration calls and a pinned fetch reference are included. Check upstream terms/author permission before redistributing it or its weights. UMR is MIT; SuperMimic and mjlab_research are Apache-2.0. Upstream assets can have additional terms.

SMPL-X body models require their own license and authorized download from https://smpl-x.is.tue.mpg.de/ . They are excluded. HumanML3D source motions/prefix and LAFAN1 references require appropriate dataset access and terms. No licensed model, raw dataset, generated trajectory archive or video is published here. Hugging Face asset references are pinned in `configs/assets.lock.json`; these are source references, not a redistribution grant.

Our fitting/conversion/evaluation adapters and NumPy metrics are consolidated from the existing research workspace. Default numerical behavior is preserved; path-based orchestration is new. The frozen evaluator omits the optional experimental exact-reset flag. Third-party APIs and algorithms remain attributed to their original projects. This private handoff does not grant a new blanket license over upstream work.
