from ..workflow.state import GraphState
from ..logger import logger
from ..core.prompts import re_write_user_query_prompt
from ..core.schemas import ReWriteQuestion


def rewrite_question(state: GraphState, *, re_write_llm) -> dict:
    """
    Rewrites the search query to improve retrieval precision and resets search/relevance context structures.
    """
    logger.debug("--- REWRITING USER QUESTION FOR RETRIEVAL ---")
    question = state["question"]
    previous_query = state.get("re_written_question", "")
    current_answer = state.get("answer", "")
    current_rewrites = state.get("re_write_counter", 0)

    # Format and invoke structured query rewriter
    formatted_prompt = re_write_user_query_prompt.format_prompt(
        question=question,
        previous_query=previous_query if previous_query else "None",
        current_answer=current_answer if current_answer else "None"
    )
    result: ReWriteQuestion = re_write_llm.invoke(formatted_prompt)
    new_rewrite_count = current_rewrites + 1

    logger.debug(f"Original Question: {question}")
    logger.debug(f"Optimized Query: {result.re_written_question}")
    logger.debug(f"Incremented Rewrite Counter: {new_rewrite_count}")

    # Return rewritten query, update counter, and reset retrieval states for a clean rerun
    return {
        "re_written_question": result.re_written_question,
        "re_write_counter": new_rewrite_count,
        "docs": [],
        "relevant_docs": [],
        "context": ""
    }
