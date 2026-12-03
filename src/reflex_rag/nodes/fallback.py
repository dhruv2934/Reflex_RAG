from ..workflow.state import GraphState
from ..logger import logger


def no_relevant_docs(state: GraphState) -> dict:
    """
    Terminal fallback node when no relevant documents are found in our retriever path.
    """
    logger.debug("--- NO RELEVANT DOCUMENTS FOUND NODE ---")
    return {
        "context": "",
        "evidence": [],
        "issup": "no_support",
        "is_use": "not_useful",
        "use_reason": "",
        "answer": "no relevant document found"
    }
