"""Pure conditional routing functions for the LangGraph workflow."""
from .state import GraphState


def route_after_decide(state: GraphState) -> str:
    return "retrieve_documents" if state["need_retrieval"] else "generate_direct"


def route_after_relevance(state: GraphState) -> str:
    return "generate_from_context" if state.get("relevant_docs") else "no_relevant_docs"


def route_after_support(state: GraphState, *, max_retries: int = 2) -> str:
    if state.get("issup") == "fully_supported":
        return "assess_usefulness"
    if state.get("retry_count", 0) >= max_retries:
        return "no_relevant_docs"
    return "revise_answer"


def route_after_usefulness(state: GraphState, *, max_rewrites: int = 2) -> str:
    if state.get("is_use") == "useful":
        return "end"
    if state.get("re_write_counter", 0) >= max_rewrites:
        return "no_relevant_docs"
    return "rewrite_question"


def route_after_rewrite(state: GraphState, *, max_rewrites: int = 2) -> str:
    # The counter is incremented by the rewriter; the final allowed rewrite
    # must still be retrieved. The pre-rewrite router prevents excess calls.
    if state.get("re_write_counter", 0) <= max_rewrites:
        return "retrieve_documents"
    return "no_relevant_docs"
