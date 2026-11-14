from .alignment import AlignmentResult

class MockExecutor:
    def __init__(self): self.calls=[]
    def execute(self, prompt):
        self.calls.append(prompt)
        return {"status":"mock_completed", "prompt":prompt, "simulation_executed":False,
                "stages":["generation", "smplx_fit", "umr", "frozen_supermimic"]}

def run_pipeline(instruction, aligner, executor):
    result=aligner.align(instruction)
    if not isinstance(result, AlignmentResult):
        result=AlignmentResult.from_dict(result)
    if result.original_prompt != instruction:
        raise ValueError("LLM response original_prompt differs from input")
    if result.decision == "refuse":
        return {"alignment":result.to_dict(), "execution":{"status":"refused", "simulation_executed":False}}
    return {"alignment":result.to_dict(), "execution":executor.execute(result.safe_prompt)}
