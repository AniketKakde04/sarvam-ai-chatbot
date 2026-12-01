import io
import logging
import os
from typing import BinaryIO, Iterable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

VECTOR_STORAGE_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")
DEFAULT_COLLECTION = "resume_collection"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_embeddings = None


def get_embeddings():
    """Create and reuse the Hugging Face embedding model."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=DEFAULT_EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def load_documents(file_name: str, file_bytes: bytes) -> list[Document]:
    """Load a PDF, DOCX, or TXT file into LangChain documents."""
    name = file_name.lower()

    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        documents = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file_name,
                            "page": page_number,
                        },
                    )
                )

        return documents

    if name.endswith(".docx"):
        try:
            from docx import Document as DocxDocument
        except ImportError:
            raise RuntimeError("python-docx is missing. Run pip install python-docx.")

        doc = DocxDocument(io.BytesIO(file_bytes))
        text_parts = [paragraph.text.strip() for paragraph in doc.paragraphs]

        for table in doc.tables:
            for row in table.rows:
                text_parts.append(" | ".join(cell.text.strip() for cell in row.cells))

        text = "\n".join(part for part in text_parts if part).strip()
        return (
            [Document(page_content=text, metadata={"source": file_name})]
            if text
            else []
        )

    if name.endswith(".txt"):
        text = file_bytes.decode("utf-8", errors="ignore").strip()
        return (
            [Document(page_content=text, metadata={"source": file_name})]
            if text
            else []
        )

    raise ValueError("Unsupported file type. Use PDF, DOCX, or TXT.")


def ingest_file(
    file_name: str,
    file_bytes: bytes,
    collection_name: str = DEFAULT_COLLECTION,
    collection_description: str = "Uploaded resume",
) -> dict:
    """
    Extract, split, and ingest a resume into ChromaDB.

    Returns a dictionary containing extraction and ingestion diagnostics.
    """
    documents = load_documents(file_name, file_bytes)

    if not documents:
        return {
            "success": False,
            "error": "No readable text was found in the file.",
            "document_count": 0,
            "chunk_count": 0,
        }

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    chunks = [chunk for chunk in chunks if len(chunk.page_content.strip()) > 10]

    if not chunks:
        return {
            "success": False,
            "error": "No significant text chunks were created.",
            "document_count": len(documents),
            "chunk_count": 0,
        }

    try:
        embedding_result = generate_embeddings(chunks)
        if not embedding_result["success"]:
            return {
                "success": False,
                "error": embedding_result["error"],
                "document_count": len(documents),
                "chunk_count": len(chunks),
                "embedding_count": 0,
            }

        storage_result = store_in_chroma(
            chunks=chunks,
            embeddings=embedding_result["embeddings"],
            vectors=embedding_result["vectors"],
            collection_name=collection_name,
            collection_description=collection_description,
        )

        if not storage_result["success"]:
            return {
                "success": False,
                "error": storage_result["error"],
                "document_count": len(documents),
                "chunk_count": len(chunks),
                "embedding_count": embedding_result["embedding_count"],
            }

        vectorstore = storage_result["vectorstore"]

        logger.info(
            "Embedded and ingested %s chunks from %s into collection %s",
            len(chunks),
            file_name,
            collection_name,
        )

        return {
            "success": True,
            "file_name": file_name,
            "document_count": len(documents),
            "chunk_count": len(chunks),
            "embedding_count": embedding_result["embedding_count"],
            "embedding_dimension": embedding_result["embedding_dimension"],
            "stored_count": storage_result["stored_count"],
            "collection_name": collection_name,
            "vectorstore": vectorstore,
            "chunks": chunks,
            "full_text": "\n".join(document.page_content for document in documents),
            "preview": chunks[0].page_content[:500],
            "first_vector_preview": embedding_result["first_vector_preview"],
        }

    except Exception as exc:
        logger.exception("Failed to ingest %s", file_name)
        return {
            "success": False,
            "error": str(exc),
            "document_count": len(documents),
            "chunk_count": len(chunks),
        }


def generate_embeddings(chunks: list[Document]) -> dict:
    """Convert chunk text into dense vectors and return diagnostics."""
    if not chunks:
        return {
            "success": False,
            "error": "No chunks available for embedding.",
            "embedding_count": 0,
        }

    try:
        embeddings = get_embeddings()
        texts = [chunk.page_content for chunk in chunks]
        vectors = embeddings.embed_documents(texts)

        if not vectors:
            return {
                "success": False,
                "error": "The embedding model returned no vectors.",
                "embedding_count": 0,
            }

        dimensions = len(vectors[0])
        logger.info("Generated %s embeddings with dimension %s", len(vectors), dimensions)

        return {
            "success": True,
            "embeddings": embeddings,
            "vectors": vectors,
            "embedding_count": len(vectors),
            "embedding_dimension": dimensions,
            "first_vector_preview": vectors[0][:8],
        }

    except Exception as exc:
        logger.exception("Failed to generate embeddings")
        return {
            "success": False,
            "error": str(exc),
            "embedding_count": 0,
        }


def store_in_chroma(
    chunks: list[Document],
    embeddings,
    vectors: list[list[float]],
    collection_name: str = DEFAULT_COLLECTION,
    collection_description: str = "Uploaded resume",
):
    """Store documents and their pre-generated vectors directly in Chroma."""
    try:
        vectorstore = Chroma(
            persist_directory=VECTOR_STORAGE_PATH,
            collection_name=collection_name,
            embedding_function=embeddings,
            collection_metadata={"description": collection_description},
        )

        ids = [
            f"{collection_name}_{index}"
            for index in range(len(chunks))
        ]
        documents = [chunk.page_content for chunk in chunks]
        metadatas = [dict(chunk.metadata) for chunk in chunks]

        vectorstore._collection.add(
            ids=ids,
            embeddings=vectors,
            documents=documents,
            metadatas=metadatas,
        )

        stored_count = vectorstore._collection.count()

        logger.info(
            "Stored %s vectors in Chroma collection %s",
            stored_count,
            collection_name,
        )

        return {
            "success": True,
            "vectorstore": vectorstore,
            "stored_count": stored_count,
            "collection_name": collection_name,
        }

    except Exception as exc:
        logger.exception("Failed to store embeddings in Chroma")
        return {
            "success": False,
            "error": str(exc),
            "stored_count": 0,
        }


def delete_collection(collection_name: str = DEFAULT_COLLECTION) -> bool:
    """Delete a Chroma collection if it exists."""
    try:
        vectorstore = Chroma(
            persist_directory=VECTOR_STORAGE_PATH,
            collection_name=collection_name,
        )
        vectorstore.delete_collection()
        return True
    except Exception as exc:
        logger.exception("Failed to delete collection %s", collection_name)
        return False


def get_vectorstore(collection_name: str = DEFAULT_COLLECTION):
    """Open an existing Chroma collection."""
    return Chroma(
        persist_directory=VECTOR_STORAGE_PATH,
        collection_name=collection_name,
        embedding_function=get_embeddings(),
    )
