from typing import List, Literal, TypedDict
from langchain_core.documents import Document

class GraphState(TypedDict):
    question: str
    need_retrieval: bool
    docs: List[Document]
    relevant_docs: List[Document]
    context: str
    answer: str
    issup: Literal['fully_supported', 'partially_supported', 'no_support']
    evidence: List[str]
    retry_count: int
    is_use: Literal['useful', 'not_useful']
    use_reason: str
    re_written_question: str
    re_write_counter: int


def initial_state(question: str) -> GraphState:
    """Create fresh per-request state; never reuse mutable state between queries."""
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    return {
        "question": question.strip(), "need_retrieval": False, "docs": [],
        "relevant_docs": [], "context": "", "answer": "", "issup": "no_support",
        "evidence": [], "retry_count": 0, "is_use": "not_useful", "use_reason": "",
        "re_written_question": "", "re_write_counter": 0,
    }
