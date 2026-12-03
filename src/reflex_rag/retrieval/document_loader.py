from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from ..logger import logger


def load_documents(data_dir: Path) -> list[Document]:
    """Load pages from PDFs in data/ (including nested folders)."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"PDF directory does not exist: {data_dir}")
    pdfs = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {data_dir}. Add your source documents first.")
    docs = []
    for path in pdfs:
        docs.extend(PyPDFLoader(str(path)).load())
    docs = [doc for doc in docs if doc.page_content.strip()]
    if not docs:
        raise ValueError("PDFs contain no extractable text. Scanned PDFs may require OCR.")
    logger.info("Loaded %s text pages from %s PDFs", len(docs), len(pdfs))
    return docs
