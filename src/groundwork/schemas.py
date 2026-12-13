"""Define the input and output formats for note checks."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator


class Schema(BaseModel):
    """Reject unexpected fields and blank text in every schema."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_min_length=1)


class NoteInput(Schema):
    source: str
    generated_note: str


class UnsupportedClaim(Schema):
    claim: str
    reason: str


class ContradictedClaim(Schema):
    claim: str
    source_says: str


class NoteOutput(Schema):
    status: Literal["ok", "requires_review"]
    unsupported_claims: list[UnsupportedClaim]
    contradicted_claims: list[ContradictedClaim]
    supported_claims: list[str]
    confidence: Literal["low", "medium", "high"]

    @model_validator(mode="after")
    def check_status(self) -> Self:
        expected = "ok"
        if self.unsupported_claims or self.contradicted_claims:
            expected = "requires_review"

        if self.status != expected:
            raise ValueError(f"Expected status '{expected}' based on the claims.")
        return self
