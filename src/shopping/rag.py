import hashlib
from functools import lru_cache
from pathlib import Path

from langchain.tools import tool
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

POLICY_PDF_PATH = Path(__file__).with_name("return-policy.pdf")
VECTOR_STORE_PATH = Path(__file__).with_name("return_policy_chroma")
COLLECTION_NAME = "return_policy"
RETRIEVAL_COUNT = 4


def _load_policy_chunks(source_hash: str) -> list[Document]:
    pages = PyPDFLoader(str(POLICY_PDF_PATH)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(pages)
    for chunk in chunks:
        chunk.metadata["policy_source_hash"] = source_hash

    if not chunks or not any(chunk.page_content.strip() for chunk in chunks):
        raise ValueError(f"No text could be extracted from {POLICY_PDF_PATH}.")
    return chunks


@lru_cache(maxsize=1)
def get_policy_vector_store() -> Chroma:
    if not POLICY_PDF_PATH.is_file():
        raise FileNotFoundError(f"Return policy PDF was not found: {POLICY_PDF_PATH}")

    source_hash = hashlib.sha256(POLICY_PDF_PATH.read_bytes()).hexdigest()
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_STORE_PATH),
    )
    indexed = vector_store.get(include=["metadatas"])
    ids = indexed["ids"]
    metadata = indexed.get("metadatas") or []

    if ids and all(
        item is not None and item.get("policy_source_hash") == source_hash
        for item in metadata
    ):
        return vector_store

    chunks = _load_policy_chunks(source_hash)
    if ids:
        vector_store.delete(ids=ids)
    vector_store.add_documents(chunks)
    return vector_store


def index_return_policy() -> int:
    """Create or refresh the persistent vector index from the return policy PDF."""
    vector_store = get_policy_vector_store()
    return len(vector_store.get(include=["metadatas"])["ids"])


@tool
def search_return_policy(question: str) -> str:
    """Retrieve relevant excerpts from the store's return, exchange, and refund policy."""
    if not question.strip():
        raise ValueError("question must not be empty")

    documents = get_policy_vector_store().similarity_search(
        question,
        k=RETRIEVAL_COUNT,
    )
    if not documents:
        return "No relevant return-policy excerpts were found."

    excerpts = []
    for document in documents:
        page = document.metadata.get("page")
        source = "return-policy.pdf"
        if isinstance(page, int):
            source += f", page {page + 1}"
        excerpts.append(f"[Source: {source}]\n{document.page_content.strip()}")
    return "\n\n---\n\n".join(excerpts)


if __name__ == "__main__":
    chunk_count = index_return_policy()
    print(f"Indexed {chunk_count} return-policy chunks in {VECTOR_STORE_PATH}.")
