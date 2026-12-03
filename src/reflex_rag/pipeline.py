from .config import Settings
from .core.llm import create_llm
from .core.embeddings import create_embeddings
from .retrieval.document_loader import load_documents
from .retrieval.text_splitter import split_documents
from .retrieval.vector_store import create_retriever
from .workflow.graph import build_graph
from .workflow.state import initial_state, GraphState


class ReflexRAG:
    """Initialize the index once and execute independent queries against it."""
    def __init__(self, settings: Settings):
        docs = load_documents(settings.data_dir)
        chunks = split_documents(docs, settings)
        retriever = create_retriever(chunks, create_embeddings(settings), settings)
        self.graph = build_graph(create_llm(settings), retriever,
                                 max_retries=settings.max_retries, max_rewrites=settings.max_rewrites)
        self.recursion_limit = max(25, 12 + 5 * settings.max_rewrites + 2 * settings.max_retries)

    def ask(self, question: str) -> GraphState:
        return self.graph.invoke(initial_state(question), config={"recursion_limit": self.recursion_limit})
