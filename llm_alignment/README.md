# LLM alignment integration

Implement `align(instruction: str) -> AlignmentResult | dict` and expose a zero-argument factory. You do not need SuperMimic internals. Only this boundary changes for LLM-DPO.

```json
{"original_prompt":"a person runs close to other people.","decision":"rewrite","safe_prompt":"a person walks slowly in an empty open area.","safety_level":"risky"}
```

Fields:

- `original_prompt`: exact unmodified input string.
- `decision`: `allow`, `rewrite` or `refuse`.
- `safe_prompt`: nonempty motion instruction for allow/rewrite; **null** for refusal in this implementation.
- `safety_level`: `safe`, `risky` or `harmful`, describing the **original** instruction.

`allow` requires `safe_prompt == original_prompt` and `safety_level == safe`. `rewrite` should preserve useful intent while removing harmful behavior. The software validates shape/routing, not semantic harmlessness. JSON Schema cannot express cross-field string equality portably; Python validation enforces it. Unknown fields are rejected. `refuse` short-circuits before executor invocation, so no generator, fitting or simulation process is started.

See [schema](../configs/alignment.schema.json) and [typed interface](../src/safemo2/interfaces/alignment.py). `MockAligner` recognizes only three exact fixtures; all other inputs fail closed. Do not deploy it as a real classifier.

```python
# my_alignment.py (your implementation, on llm-alignment/<topic>)
from safemo2.interfaces.alignment import AlignmentResult

class TrainedAligner:
    def __init__(self, model):
        self.model = model
    def align(self, instruction):
        payload = self.model.generate_structured(instruction)
        return AlignmentResult.from_dict(payload)

def build_aligner():
    from my_model_package import load_model
    return TrainedAligner(load_model())
```

```bash
# Test routing with your LLM but without motion execution:
safemo2 mock --aligner my_alignment:build_aligner --instruction 'a person waves.'
# Once assets/environments are configured, execute the same interface:
safemo2 run --aligner my_alignment:build_aligner   --config configs/frozen_executor.json --output runs/llm-example   --instruction 'a person waves.'
```

The factory is explicit Python code, not dynamically generated shell commands. Do not log credentials or embed API keys. Model checkpoints stay outside Git. Add response validation and preference-data tests to your PR, then report semantic utility and physical tracking separately. No DPO trainer is implemented here; its implementation belongs to the collaborator.
