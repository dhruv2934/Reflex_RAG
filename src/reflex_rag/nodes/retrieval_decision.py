from ..workflow.state import GraphState
from ..logger import logger
from ..core.prompts import router_prompt
from ..core.schemas import RetrievalDecision


def decide_retrieval(state: GraphState, *, structured_router_llm) -> dict:
    """
    Analyzes the user question and decides whether retrieval from FAISS is needed.
    """
    logger.debug("--- DECIDING RETRIEVAL NEED ---")
    question = state["question"]

    # Format prompt and invoke structured LLM
    formatted_prompt = router_prompt.format_prompt(question=question)
    decision: RetrievalDecision = structured_router_llm.invoke(formatted_prompt)

    logger.debug(f"Decision: Should retrieve? -> {decision.should_retrieve}")
    return {"need_retrieval": decision.should_retrieve}
