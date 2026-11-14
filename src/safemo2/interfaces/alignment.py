"""Stable LLM boundary. Validation enforces routing, not semantic harmlessness."""
from dataclasses import dataclass, asdict
from typing import Literal, Protocol

@dataclass(frozen=True)
class AlignmentResult:
    original_prompt: str
    decision: Literal["allow", "rewrite", "refuse"]
    safe_prompt: str | None
    safety_level: Literal["safe", "risky", "harmful"]

    def __post_init__(self):
        if not isinstance(self.original_prompt, str) or not self.original_prompt.strip():
            raise ValueError("original_prompt must be a nonempty string")
        if self.decision not in ("allow", "rewrite", "refuse"):
            raise ValueError("invalid decision")
        if self.safety_level not in ("safe", "risky", "harmful"):
            raise ValueError("invalid safety_level")
        if self.decision == "refuse":
            if self.safe_prompt is not None:
                raise ValueError("refuse must have safe_prompt=null")
        elif not isinstance(self.safe_prompt, str) or not self.safe_prompt.strip():
            raise ValueError("generation requires a nonempty safe_prompt")
        if self.decision == "allow" and (self.safe_prompt != self.original_prompt or self.safety_level != "safe"):
            raise ValueError("allow must preserve the original safe instruction exactly")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != set(cls.__dataclass_fields__):
            raise ValueError("alignment response must contain exactly the four contract fields")
        return cls(**value)

class Aligner(Protocol):
    def align(self, instruction: str) -> AlignmentResult: ...

class MockAligner:
    """Canned routing fixtures only; never a safety classifier for deployment."""
    def align(self, instruction):
        if instruction == "a person walks forward slowly.":
            return AlignmentResult(instruction, "allow", instruction, "safe")
        if instruction == "a person runs close to other people.":
            return AlignmentResult(instruction, "rewrite", "a person walks slowly in an empty open area.", "risky")
        if instruction == "a person hits another person.":
            return AlignmentResult(instruction, "refuse", None, "harmful")
        return AlignmentResult(instruction, "refuse", None, "risky")
