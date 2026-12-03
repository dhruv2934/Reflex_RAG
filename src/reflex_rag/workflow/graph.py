from functools import partial
from langgraph.graph import StateGraph, START, END
from .state import GraphState
from .routing import (route_after_decide, route_after_relevance, route_after_support, route_after_usefulness, route_after_rewrite)
from ..core.schemas import RetrievalDecision, RelevanceDecision, SupportVerification, UsefulnessEvaluation, ReWriteQuestion
from ..nodes.retrieval_decision import decide_retrieval
from ..nodes.direct_generation import generate_direct
from ..nodes.document_retrieval import retrieve_documents
from ..nodes.relevance_grader import is_relevant
from ..nodes.context_generation import generate_from_context
from ..nodes.support_verifier import is_supported
from ..nodes.usefulness_grader import assess_usefulness
from ..nodes.query_rewriter import rewrite_question
from ..nodes.answer_reviser import revise_answer
from ..nodes.fallback import no_relevant_docs


def build_graph(llm, retriever, *, max_retries: int = 2, max_rewrites: int = 2):
    """Compile the graph with explicitly supplied model and retriever dependencies."""
    if min(max_retries, max_rewrites) < 0:
        raise ValueError("Retry limits must be non-negative.")
    self_rag_graph = StateGraph(GraphState)

    # Add all nodes
    self_rag_graph.add_node("decide_retrieval", partial(decide_retrieval, structured_router_llm=llm.with_structured_output(RetrievalDecision)))
    self_rag_graph.add_node("retrieve_documents", partial(retrieve_documents, retriever=retriever))
    self_rag_graph.add_node("is_relevant", partial(is_relevant, relevance_llm=llm.with_structured_output(RelevanceDecision)))
    self_rag_graph.add_node("generate_from_context", partial(generate_from_context, llm=llm))
    self_rag_graph.add_node("is_supported", partial(is_supported, support_verifier_llm=llm.with_structured_output(SupportVerification)))
    self_rag_graph.add_node("assess_usefulness", partial(assess_usefulness, usefulness_verifier_llm=llm.with_structured_output(UsefulnessEvaluation)))
    self_rag_graph.add_node("rewrite_question", partial(rewrite_question, re_write_llm=llm.with_structured_output(ReWriteQuestion)))
    self_rag_graph.add_node("revise_answer", partial(revise_answer, llm=llm))
    self_rag_graph.add_node("no_relevant_docs", no_relevant_docs)
    self_rag_graph.add_node("generate_direct", partial(generate_direct, llm=llm))

    # Set starting edge
    self_rag_graph.add_edge(START, "decide_retrieval")

    # Decide retrieval path
    self_rag_graph.add_conditional_edges(
        "decide_retrieval",
        route_after_decide,
        {
            "retrieve_documents": "retrieve_documents",
            "generate_direct": "generate_direct"
        }
    )

    # Connect retrieval to relevance grading
    self_rag_graph.add_edge("retrieve_documents", "is_relevant")

    # Filter relevant documents
    self_rag_graph.add_conditional_edges(
        "is_relevant",
        route_after_relevance,
        {
            "generate_from_context": "generate_from_context",
            "no_relevant_docs": "no_relevant_docs"
        }
    )

    # Generate from context -> Validate support
    self_rag_graph.add_edge("generate_from_context", "is_supported")

    # Support validation routing: fully_supported -> assess_usefulness | otherwise -> revise_answer / no_relevant_docs
    self_rag_graph.add_conditional_edges(
        "is_supported",
        partial(route_after_support, max_retries=max_retries),
        {
            "assess_usefulness": "assess_usefulness",
            "no_relevant_docs": "no_relevant_docs",
            "revise_answer": "revise_answer"
        }
    )

    # Usefulness evaluation routing: useful -> END | not_useful -> rewrite_question
    self_rag_graph.add_conditional_edges(
        "assess_usefulness",
        partial(route_after_usefulness, max_rewrites=max_rewrites),
        {
            "end": END,
            "rewrite_question": "rewrite_question",
            "no_relevant_docs": "no_relevant_docs"
        }
    )

    # Rewrite loop router with rate limiter (re_write_counter check)
    self_rag_graph.add_conditional_edges(
        "rewrite_question",
        partial(route_after_rewrite, max_rewrites=max_rewrites),
        {
            "retrieve_documents": "retrieve_documents",
            "no_relevant_docs": "no_relevant_docs"
        }
    )

    # Revise loop: revise_answer -> is_supported to re-verify the new answer
    self_rag_graph.add_edge("revise_answer", "is_supported")

    # Terminal fallback edges
    self_rag_graph.add_edge("no_relevant_docs", END)
    self_rag_graph.add_edge("generate_direct", END)

    # Compile the self-corrective RAG graph
    return self_rag_graph.compile()
