from langchain_community.vectorstores import FAISS
from ..config import Settings


def create_retriever(chunks, embeddings, settings: Settings):
    if not chunks:
        raise ValueError("Cannot build FAISS index without document chunks.")
    store = FAISS.from_documents(chunks, embeddings)
    return store.as_retriever(search_kwargs={"k": settings.top_k})
