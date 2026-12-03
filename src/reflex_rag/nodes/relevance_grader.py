from ..workflow.state import GraphState
from ..logger import logger
from ..core.prompts import relevance_prompt
from ..core.schemas import RelevanceDecision


def is_relevant(state: GraphState, *, relevance_llm) -> dict:
    """
    Iterates over all retrieved document chunks in state['docs'], grades their relevance,
    and filters them into state['relevant_docs'].
    """
    logger.debug("--- GRADING DOCUMENT RELEVANCE ---")
    question = state["question"]
    retrieved_docs = state.get("docs", [])

    temp_relevant_docs = []

    for idx, doc in enumerate(retrieved_docs):
        # Format context with prompt
        formatted_prompt = relevance_prompt.format_prompt(question=question, context=doc.page_content)

        # Invoke the grading structured LLM
        decision: RelevanceDecision = relevance_llm.invoke(formatted_prompt)

        if decision.is_relevant:
            logger.debug(f"  - Chunk {idx + 1}: RELEVANT")
            temp_relevant_docs.append(doc)
        else:
            logger.debug(f"  - Chunk {idx + 1}: NOT RELEVANT")

    logger.debug(f"Total relevant documents retained: {len(temp_relevant_docs)} / {len(retrieved_docs)}")
    return {"relevant_docs": temp_relevant_docs}
