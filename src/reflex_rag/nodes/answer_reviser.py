from ..workflow.state import GraphState
from ..logger import logger
from ..core.prompts import revise_prompt


def revise_answer(state: GraphState, *, llm) -> dict:
    """
    Revises the generated answer strictly using context-derived quotes and increments the retry_count.
    """
    logger.debug("--- REVISING ANSWER WITH STRICTOR QUOTE RULES ---")
    question = state["question"]
    current_answer = state["answer"]
    context = state.get("context", "")
    current_retries = state.get("retry_count", 0)

    # Invoke LLM using the revise prompt
    formatted_messages = revise_prompt.format_messages(
        question=question,
        answer=current_answer,
        context=context
    )
    response = llm.invoke(formatted_messages)

    revised_answer = response.content
    new_retry_count = current_retries + 1

    logger.debug(f"Revision successful. Updated retry_count: {new_retry_count}")
    logger.debug(f"New Revised Answer: {revised_answer}")

    return {
        "answer": revised_answer,
        "retry_count": new_retry_count
    }
