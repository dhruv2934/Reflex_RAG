from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ..config import Settings
from ..logger import logger


def split_documents(docs: list[Document], settings: Settings) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap, length_function=len, is_separator_regex=False)
    chunks = splitter.split_documents(docs)
    logger.info("Created %s chunks", len(chunks))
    return chunks
