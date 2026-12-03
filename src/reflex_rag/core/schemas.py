from typing import List, Literal
from pydantic import BaseModel, Field

class RetrievalDecision(BaseModel):
    """
    Binary decision to determine if external document retrieval is needed to reliably answer the query.
    """
    should_retrieve: bool = Field(
        description="True if external corporate documents are needed to answer reliably, False if it is a general query or greeting."
    )


class RelevanceDecision(BaseModel):
    """
    Binary decision indicating whether a retrieved document chunk contains information relevant to the user query.
    """
    is_relevant: bool = Field(
        description="True if the document chunk helps answer the user's question, False otherwise."
    )


class SupportVerification(BaseModel):
    issup: Literal['fully_supported', 'partially_supported', 'no_support'] = Field(
        description="The evaluation of whether the answer is supported by the context."
    )
    evidence: List[str] = Field(
        description="A list of exact text segments or direct sentences from the provided context that serve as evidence."
    )


class UsefulnessEvaluation(BaseModel):
    """
    Evaluates whether the generated answer is genuinely useful, direct, and specifically answers the user's question.
    """
    is_use: Literal['useful', 'not_useful'] = Field(
        description="Evaluation of the usefulness of the answer: 'useful' if the answer is direct and informative, 'not_useful' if generic, off-topic, or evasive."
    )
    reason: str = Field(
        description="Detailed reasoning behind the usefulness decision, analyzing if the answer addressed the core query."
    )


class ReWriteQuestion(BaseModel):
    """
    Schema for the rewritten query optimized for vector database retrieval.
    """
    re_written_question: str = Field(
        description="The newly drafted query optimized for semantic search retrieval in company documents."
    )
