from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from ..config import Settings


def create_embeddings(settings: Settings):
    return NVIDIAEmbeddings(model=settings.embedding_model, api_key=settings.api_key,
                            base_url=settings.base_url, truncate="END")
