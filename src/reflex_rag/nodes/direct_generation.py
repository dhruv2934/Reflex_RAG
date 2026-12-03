from ..workflow.state import GraphState
from ..logger import logger
from ..core.prompts import direct_generation_prompt


def generate_direct(state: GraphState, *, llm) -> dict:
    """
    Generates an answer directly without using vector store retrieval.
    """
    logger.debug("--- GENERATING DIRECTLY (NO RETRIEVAL) ---")
    question = state["question"]

    # Format messages directly using the prompt template
    messages = direct_generation_prompt.format_messages(question=question)

    # Invoke the LLM directly
    response = llm.invoke(messages)

    return {"answer": response.content}
