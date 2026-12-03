from ..workflow.state import GraphState
from ..logger import logger


def retrieve_documents(state: GraphState, *, retriever) -> dict:
    """
    Retrieves relevant document chunks from the FAISS vector database based on the user question
    or the optimized rewritten query if available.
    """
    logger.debug("--- RETRIEVING DOCUMENTS ---")
    # Use the rewritten query if it has been optimized by our re-writer node
    query = state.get("re_written_question", "")
    if not query:
        query = state["question"]

    logger.debug(f"Searching with query: '{query}'")

    # Retrieve document chunks using the FAISS retriever (configured for k=3)
    retrieved_docs = retriever.invoke(query)
    logger.debug(f"Retrieved {len(retrieved_docs)} chunks from the vector database.")

    return {"docs": retrieved_docs}
