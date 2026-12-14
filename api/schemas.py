"""Request and response models for the Stage 1 API bridge."""

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class ResearchRequest(BaseModel):
    """Input accepted by the React research composer."""

    query: str = Field(..., min_length=1, description="AI research question")
    thread_id: Optional[str] = None
    provider: Literal["ollama", "gemini", "openai"] = "ollama"
    focus_areas: list[str] = Field(
        default_factory=list,
        description="Prototype-only UI selections; not used for retrieval in Stage 1",
    )

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class ResearchResponse(BaseModel):
    """The agent's answer and the papers and passages it was given."""

    answer: str
    # arxiv_id, title, abstract, url, rank
    papers: list[dict[str, Any]] = Field(default_factory=list)
    # paper_id (arXiv ID), title, section_title, chunk_text, chunk_index, score, rank, url
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    suggested_query: str = ""
