from ..workflow.state import GraphState
from ..logger import logger
from ..core.prompts import rag_generation_prompt


def generate_from_context(state: GraphState, *, llm) -> dict:
    """
    Combines the relevant documents into a single context string, formats the prompt, and invokes the LLM.
    """
    logger.debug("--- GENERATING ANSWER FROM CONTEXT ---")
    question = state["question"]
    relevant_docs = state.get("relevant_docs", [])

    # Combine relevant documents page contents
    if relevant_docs:
        formatted_context = "\n\n".join([doc.page_content for doc in relevant_docs])
    else:
        formatted_context = ""

    # Format context and prompt then query LLM
    messages = rag_generation_prompt.format_messages(question=question, context=formatted_context)
    response = llm.invoke(messages)

    return {
        "context": formatted_context,
        "answer": response.content
    }
