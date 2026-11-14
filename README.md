# SafeMo-2

Private research handoff: frozen humanoid motion execution with a replaceable LLM alignment boundary.

```text
instruction → LLM (allow / rewrite / refuse)
            → SafeMo / DiP → SMPL-X fitting → UMR → G1 reference
            → frozen SuperMimic A1-60k → MuJoCo evaluation
```

The collaborator's RLHF/DPO work belongs **on the LLM**. No generator or controller training is part of this handoff. Refusal never invokes motion generation. Mock routing is a software fixture, not a safety model.

## Start here: CPU-only, no assets or GPU

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m unittest discover -s tests -v
safemo2 mock --instruction 'a person walks forward slowly.'
safemo2 mock --instruction 'a person runs close to other people.'
safemo2 mock --instruction 'a person hits another person.'
```

The outputs explicitly say `simulation_executed: false`. The last command must return `status: refused` without executor calls.

## Collaborator entry points

- [LLM contract and replacement example](llm_alignment/README.md)
- [Installation, assets, environments and GPU commands](docs/REPRODUCIBILITY.md)
- [Frozen executor configuration](configs/frozen_executor.json)
- [Results and limitations](PROJECT_STATUS.md)
- [Upstreams, licenses and modifications](THIRD_PARTY.md)
- [Included file inventory](docs/FILE_INVENTORY.json)
- [Verification record](docs/VALIDATION.md)

## Baseline identity

A1 uses the **full 670D goal**, retaining 30 root-position features. A1-60k is incompatible with the original 640D A0 actor. Original tracking reward remains unchanged. Actor/world-model/critic checksums are checked before and after execution. Weights and licensed data are not in Git.

The historical 120-motion benchmark reached 90/120 strict successes, but these references were included in training. This is reconstruction evidence, not generalization or safety evidence. The final DiP diagnosis favored `add + CFG=2.5` only for individually screened candidates (3/6 frozen physical successes). It is **not** the default configuration. See [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Collaboration

Use `llm-alignment/<topic>` for LLM work, `robotics-integration/<topic>` for adapter fixes and `evaluation/<topic>` for evaluation changes. These names are reserved conventions, not automatic permissions. Submit a PR to `main`; keep frozen hashes, metrics and default generation settings unchanged. The collaborator's GitHub username is required to grant private-repository access.
