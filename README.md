# Resume RAG Module (`rag.py`)

This README explains every executable and structural line in [`rag.py`](rag.py). The module extracts text from PDF, DOCX, and TXT files, splits it into chunks, creates Hugging Face embeddings, stores them in a persistent Chroma database, and provides functions for reopening or deleting collections.

## Architecture

```text
Uploaded file
    |
    v
load_documents() ----> LangChain Document objects
    |
    v
ingest_file()
    |
    +--> RecursiveCharacterTextSplitter
    |       |
    |       v
    |    text chunks
    |
    +--> generate_embeddings()
    |       |
    |       v
    |    dense vectors
    |
    +--> store_in_chroma()
            |
            v
      Persistent Chroma DB
```

## Installation

Install the project dependencies:

```powershell
python -m pip install -r requirements.txt
python -m pip install python-docx
```

Python DOCX support is used only when a `.docx` file is processed.

## Basic usage

```python
from rag import ingest_file, get_vectorstore, delete_collection

with open("resume.pdf", "rb") as resume:
    result = ingest_file("resume.pdf", resume.read())

if result["success"]:
    vectorstore = result["vectorstore"]
    matches = vectorstore.similarity_search("What Python experience is listed?", k=3)

delete_collection("resume_collection")
```

## Imports and dependencies

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import io` | Imports the in-memory binary stream utilities used to read uploaded files. |
| 2 | `import logging` | Imports Python's structured logging framework. |
| 3 | `import os` | Imports operating-system utilities for building paths and reading directories. |
| 4 | `from typing import BinaryIO, Iterable` | Imports type hints; `BinaryIO` and `Iterable` are currently available for typing but are not used directly in this module. |
| 6 | `from langchain_chroma import Chroma` | Imports LangChain's Chroma vector-store implementation. |
| 7 | `from langchain_core.documents import Document` | Imports LangChain's document container with text and metadata. |
| 8 | `from langchain_huggingface import HuggingFaceEmbeddings` | Imports the Hugging Face embedding-model adapter. |
| 9 | `from langchain_text_splitters import RecursiveCharacterTextSplitter` | Imports the recursive text splitter used to divide documents into chunks. |
| 10 | `from pypdf import PdfReader` | Imports the PDF reader used to extract text from PDF pages. |

## Logging configuration

| Line | Code | Explanation |
|---:|---|---|
| 12 | `logging.basicConfig(level=logging.INFO)` | Configures the root logger to emit informational, warning, and error messages. |
| 13 | `logger = logging.getLogger(__name__)` | Creates a logger named after this module (`rag`). |

## Constants and cached state

| Line | Code | Explanation |
|---:|---|---|
| 15 | `VECTOR_STORAGE_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")` | Builds an absolute-style path to the `chroma_db` folder beside `rag.py`, so Chroma storage is tied to the project rather than the process's working directory. |
| 16 | `DEFAULT_COLLECTION = "resume_collection"` | Sets the default Chroma collection name. |
| 17 | `DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"` | Defines the Hugging Face embedding model used for converting text to vectors. |
| 19 | `_embeddings = None` | Initializes an in-memory cache for a shared embedding-model instance. |

## `get_embeddings()`

| Line | Code | Explanation |
|---:|---|---|
| 22 | `def get_embeddings():` | Defines the factory for obtaining the embedding model. |
| 23 | `"""Create and reuse the Hugging Face embedding model."""` | Documents the function's purpose. |
| 24 | `global _embeddings` | Allows the function to read and replace the module-level `_embeddings` cache. |
| 25 | `if _embeddings is None:` | Checks whether an embedding-model instance has not yet been created. |
| 26 | `_embeddings = HuggingFaceEmbeddings(` | Creates and stores the embedding-model instance in the cache. |
| 27 | `model_name=DEFAULT_EMBEDDING_MODEL,` | Selects the configured Hugging Face model. |
| 28 | `model_kwargs={"device": "cpu"},` | Runs model inference on the CPU. |
| 29 | `encode_kwargs={"normalize_embeddings": True},` | Normalizes each generated vector to unit length, which is useful for similarity search. |
| 30 | `)` | Completes the `HuggingFaceEmbeddings` constructor call. |
| 31 | `return _embeddings` | Returns the newly created model or the previously cached instance. |

## `load_documents()`

| Line | Code | Explanation |
|---:|---|---|
| 34 | `def load_documents(file_name: str, file_bytes: bytes) -> list[Document]:` | Defines text extraction and declares that it accepts a file name and raw bytes and returns LangChain documents. |
| 35 | `"""Load a PDF, DOCX, or TXT file into LangChain documents."""` | Documents the supported formats and return type. |
| 36 | `name = file_name.lower()` | Converts the file name to lowercase so format checks are case-insensitive. |
| 38 | `if name.endswith(".pdf"):` | Checks whether the file is a PDF. |
| 39 | `reader = PdfReader(io.BytesIO(file_bytes))` | Creates an in-memory binary stream and opens it as a PDF. |
| 40 | `documents = []` | Creates an empty list that will hold one document per readable page. |
| 42 | `for page_number, page in enumerate(reader.pages, start=1):` | Iterates through PDF pages, numbering the first page as `1`. |
| 43 | `text = (page.extract_text() or "").strip()` | Extracts page text, substitutes an empty string if extraction returns `None`, and removes surrounding whitespace. |
| 44 | `if text:` | Processes the page only when extracted text is not empty. |
| 45 | `documents.append(` | Starts appending a LangChain document to the page list. |
| 46 | `Document(` | Creates a LangChain document object. |
| 47 | `page_content=text,` | Places the extracted page text into the document's main content field. |
| 48 | `metadata={` | Starts the document metadata dictionary. |
| 49 | `"source": file_name,` | Stores the original uploaded file name as source metadata. |
| 50 | `"page": page_number,` | Stores the one-based PDF page number. |
| 51 | `},` | Ends the metadata dictionary. |
| 52 | `)` | Completes creation of the `Document`. |
| 53 | `)` | Completes the `documents.append(...)` call. |
| 55 | `return documents` | Returns all readable PDF page documents. |
| 57 | `if name.endswith(".docx"):` | Checks whether the file is a DOCX document. |
| 58 | `try:` | Begins an optional-import block for DOCX support. |
| 59 | `from docx import Document as DocxDocument` | Imports the python-docx document class under a distinct name to avoid conflict with LangChain `Document`. |
| 60 | `except ImportError:` | Handles an unavailable python-docx dependency. |
| 61 | `raise RuntimeError("python-docx is missing. Run pip install python-docx.")` | Raises a clear installation error instead of returning an ambiguous failure. |
| 63 | `doc = DocxDocument(io.BytesIO(file_bytes))` | Opens the uploaded DOCX bytes with python-docx. |
| 64 | `text_parts = [paragraph.text.strip() for paragraph in doc.paragraphs]` | Extracts and trims text from every document paragraph. |
| 66 | `for table in doc.tables:` | Iterates through tables in the DOCX document. |
| 67 | `for row in table.rows:` | Iterates through every row in the current table. |
| 68 | `text_parts.append(" | ".join(cell.text.strip() for cell in row.cells))` | Formats a table row by joining trimmed cell text with pipe separators. |
| 70 | `text = "\n".join(part for part in text_parts if part).strip()` | Joins non-empty text parts with newlines and removes surrounding whitespace. |
| 71 | `return (` | Starts the conditional document return. |
| 72 | `[Document(page_content=text, metadata={"source": file_name})]` | Creates one LangChain document when text exists. |
| 73 | `if text` | Checks for non-empty extracted text. |
| 74 | `else []` | Returns no documents when no readable text is found. |
| 75 | `)` | Completes the conditional return expression. |
| 77 | `if name.endswith(".txt"):` | Checks whether the file is plain text. |
| 78 | `text = file_bytes.decode("utf-8", errors="ignore").strip()` | Decodes bytes as UTF-8, skips undecodable bytes, and trims whitespace. |
| 79 | `return (` | Starts the conditional document return. |
| 80 | `[Document(page_content=text, metadata={"source": file_name})]` | Creates one text document if text was found. |
| 81 | `if text` | Evaluates whether the text is non-empty. |
| 82 | `else []` | Returns an empty list for an empty text file. |
| 83 | `)` | Completes the conditional return expression. |
| 85 | `raise ValueError("Unsupported file type. Use PDF, DOCX, or TXT.")` | Rejects file names that do not end in a supported extension. |

## `ingest_file()`

| Line | Code | Explanation |
|---:|---|---|
| 88 | `def ingest_file(` | Begins the main document-ingestion function. |
| 89 | `file_name: str,` | Declares the original file name parameter. |
| 90 | `file_bytes: bytes,` | Declares the uploaded file's raw byte content. |
| 91 | `collection_name: str = DEFAULT_COLLECTION,` | Names the target Chroma collection; it defaults to `resume_collection`. |
| 92 | `collection_description: str = "Uploaded resume",` | Provides collection metadata; it defaults to “Uploaded resume”. |
| 93 | `) -> dict:` | Marks the return value as a dictionary. |
| 94 | `"""` | Starts the ingestion docstring. |
| 95 | `Extract, split, and ingest a resume into ChromaDB.` | Summarizes the function's workflow. |
| 97 | `Returns a dictionary containing extraction and ingestion diagnostics.` | States that callers receive success data or diagnostic errors. |
| 98 | `"""` | Ends the ingestion docstring. |
| 99 | `documents = load_documents(file_name, file_bytes)` | Extracts source documents before chunking or embedding. |
| 101 | `if not documents:` | Checks whether extraction found no usable text. |
| 102 | `return {` | Begins the early diagnostic result dictionary. |
| 103 | `"success": False,` | Marks the operation as unsuccessful. |
| 104 | `"error": "No readable text was found in the file.",` | Explains why ingestion stopped. |
| 105 | `"document_count": 0,` | Reports that no source documents were produced. |
| 106 | `"chunk_count": 0,` | Reports that no chunks were produced. |
| 107 | `}` | Completes the early result dictionary. |
| 109 | `splitter = RecursiveCharacterTextSplitter(` | Creates a text splitter for the extracted documents. |
| 110 | `chunk_size=800,` | Targets chunks of about 800 characters. |
| 111 | `chunk_overlap=100,` | Reuses 100 characters between adjacent chunks to preserve context. |
| 112 | `separators=["\n\n", "\n", ". ", " ", ""],` | Defines preferred split boundaries, from paragraphs to characters. |
| 113 | `)` | Completes the splitter constructor. |
| 114 | `chunks = splitter.split_documents(documents)` | Splits every source document into smaller LangChain documents. |
| 115 | `chunks = [chunk for chunk in chunks if len(chunk.page_content.strip()) > 10]` | Removes chunks containing 10 characters or fewer after trimming. |
| 117 | `if not chunks:` | Checks whether filtering left any significant chunks. |
| 118 | `return {` | Begins another early diagnostic result. |
| 119 | `"success": False,` | Marks ingestion as unsuccessful. |
| 120 | `"error": "No significant text chunks were created.",` | Reports the chunking failure. |
| 121 | `"document_count": len(documents),` | Reports how many source documents were extracted. |
| 122 | `"chunk_count": 0,` | Reports that no usable chunks survived filtering. |
| 123 | `}` | Completes the result dictionary. |
| 125 | `try:` | Starts the embedding-and-storage exception boundary. |
| 126 | `embedding_result = generate_embeddings(chunks)` | Converts text chunks into vectors and collects embedding diagnostics. |
| 127 | `if not embedding_result["success"]:` | Checks whether embedding generation failed. |
| 128 | `return {` | Starts the embedding-failure result dictionary. |
| 129 | `"success": False,` | Marks ingestion as unsuccessful. |
| 130 | `"error": embedding_result["error"],` | Reuses the specific embedding error. |
| 131 | `"document_count": len(documents),` | Reports source-document count. |
| 132 | `"chunk_count": len(chunks),` | Reports usable chunk count. |
| 133 | `"embedding_count": 0,` | Reports that no embeddings were stored or generated successfully. |
| 134 | `}` | Completes the failure dictionary. |
| 136 | `storage_result = store_in_chroma(` | Starts Chroma storage and passes the complete storage configuration. |
| 137 | `chunks=chunks,` | Supplies the filtered text chunks. |
| 138 | `embeddings=embedding_result["embeddings"],` | Supplies the embedding instance, which Chroma needs for later searches. |
| 139 | `vectors=embedding_result["vectors"],` | Supplies the already generated vector values. |
| 140 | `collection_name=collection_name,` | Supplies the target collection name. |
| 141 | `collection_description=collection_description,` | Supplies collection metadata. |
| 142 | `)` | Completes the `store_in_chroma` call. |
| 144 | `if not storage_result["success"]:` | Checks whether storage failed. |
| 145 | `return {` | Starts the storage-failure result dictionary. |
| 146 | `"success": False,` | Marks ingestion as unsuccessful. |
| 147 | `"error": storage_result["error"],` | Reuses the storage-specific error message. |
| 148 | `"document_count": len(documents),` | Reports source-document count. |
| 149 | `"chunk_count": len(chunks),` | Reports chunk count. |
| 150 | `"embedding_count": embedding_result["embedding_count"],` | Reports how many vectors were generated before storage failed. |
| 151 | `}` | Completes the storage-failure dictionary. |
| 153 | `vectorstore = storage_result["vectorstore"]` | Saves the successfully created Chroma object for later use. |
| 155 | `logger.info(` | Logs the successful ingestion event. |
| 156 | `"Embedded and ingested %s chunks from %s into collection %s",` | Defines the log-message format with three placeholders. |
| 157 | `len(chunks),` | Supplies the chunk count for the first placeholder. |
| 158 | `file_name,` | Supplies the file name for the second placeholder. |
| 159 | `collection_name,` | Supplies the collection name for the third placeholder. |
| 160 | `)` | Completes the logging call. |
| 162 | `return {` | Begins the successful ingestion result dictionary. |
| 163 | `"success": True,` | Marks the complete operation as successful. |
| 164 | `"file_name": file_name,` | Includes the original uploaded file name. |
| 165 | `"document_count": len(documents),` | Reports how many source documents were extracted. |
| 166 | `"chunk_count": len(chunks),` | Reports the number of chunks submitted for embedding. |
| 167 | `"embedding_count": embedding_result["embedding_count"],` | Reports how many vectors were generated. |
| 168 | `"embedding_dimension": embedding_result["embedding_dimension"],` | Reports the vector size. |
| 169 | `"stored_count": storage_result["stored_count"],` | Reports the number of records now in the collection. |
| 170 | `"collection_name": collection_name,` | Reports the collection used for storage. |
| 171 | `"vectorstore": vectorstore,` | Includes the live Chroma object for immediate queries. |
| 172 | `"chunks": chunks,` | Includes the chunk documents for optional diagnostics or downstream use. |
| 173 | `"full_text": "\n".join(document.page_content for document in documents),` | Reconstructs the extracted text by joining source-document content. |
| 174 | `"preview": chunks[0].page_content[:500],` | Returns a maximum 500-character preview of the first chunk. |
| 175 | `"first_vector_preview": embedding_result["first_vector_preview"],` | Includes the first eight values of the first embedding vector. |
| 176 | `}` | Completes the success dictionary. |
| 178 | `except Exception as exc:` | Catches otherwise unhandled exceptions during the ingestion workflow. |
| 179 | `logger.exception("Failed to ingest %s", file_name)` | Logs the full traceback and identifies the file being processed. |
| 180 | `return {` | Begins the unhandled-error result dictionary. |
| 181 | `"success": False,` | Marks ingestion as unsuccessful. |
| 182 | `"error": str(exc),` | Converts the caught exception into a caller-readable string. |
| 183 | `"document_count": len(documents),` | Reports source-document count even when later stages fail. |
| 184 | `"chunk_count": len(chunks),` | Reports chunk count even when embedding or storage fails. |
| 185 | `}` | Completes the unhandled-error dictionary. |

## `generate_embeddings()`

| Line | Code | Explanation |
|---:|---|---|
| 188 | `def generate_embeddings(chunks: list[Document]) -> dict:` | Defines embedding generation and declares a list of LangChain documents as input. |
| 189 | `"""Convert chunk text into dense vectors and return diagnostics."""` | Summarizes embedding behavior and diagnostic output. |
| 190 | `if not chunks:` | Rejects embedding generation when no chunks exist. |
| 191 | `return {` | Begins the empty-input result. |
| 192 | `"success": False,` | Marks embedding generation as unsuccessful. |
| 193 | `"error": "No chunks available for embedding.",` | Provides the reason for failure. |
| 194 | `"embedding_count": 0,` | Reports that zero vectors were produced. |
| 195 | `}` | Completes the empty-input result. |
| 197 | `try:` | Starts the embedding exception boundary. |
| 198 | `embeddings = get_embeddings()` | Obtains the shared cached embedding model. |
| 199 | `texts = [chunk.page_content for chunk in chunks]` | Converts document objects into a list of plain text strings. |
| 200 | `vectors = embeddings.embed_documents(texts)` | Generates one dense vector for each chunk. |
| 202 | `if not vectors:` | Checks whether the model unexpectedly returned an empty result. |
| 203 | `return {` | Begins the no-vectors result. |
| 204 | `"success": False,` | Marks embedding generation as unsuccessful. |
| 205 | `"error": "The embedding model returned no vectors.",` | Describes the model output problem. |
| 206 | `"embedding_count": 0,` | Reports zero embeddings. |
| 207 | `}` | Completes the no-vectors result. |
| 209 | `dimensions = len(vectors[0])` | Calculates the number of values in the first vector. |
| 210 | `logger.info("Generated %s embeddings with dimension %s", len(vectors), dimensions)` | Logs the generated vector count and their dimension. |
| 212 | `return {` | Begins the successful embedding result. |
| 213 | `"success": True,` | Marks embedding generation as successful. |
| 214 | `"embeddings": embeddings,` | Includes the embedding model for later Chroma operations. |
| 215 | `"vectors": vectors,` | Includes the complete generated vector list. |
| 216 | `"embedding_count": len(vectors),` | Reports the number of vectors produced. |
| 217 | `"embedding_dimension": dimensions,` | Reports the vector dimension. |
| 218 | `"first_vector_preview": vectors[0][:8],` | Includes only the first eight values of the first vector for previews. |
| 219 | `}` | Completes the success dictionary. |
| 221 | `except Exception as exc:` | Catches model-loading or vector-generation exceptions. |
| 222 | `logger.exception("Failed to generate embeddings")` | Logs the exception and traceback. |
| 223 | `return {` | Begins the embedding-error result. |
| 224 | `"success": False,` | Marks embedding generation as unsuccessful. |
| 225 | `"error": str(exc),` | Returns the exception message to the caller. |
| 226 | `"embedding_count": 0,` | Reports that no embeddings were accepted as successful. |
| 227 | `}` | Completes the embedding-error dictionary. |

## `store_in_chroma()`

| Line | Code | Explanation |
|---:|---|---|
| 230 | `def store_in_chroma(` | Defines direct storage of pre-generated vectors in Chroma. |
| 231 | `chunks: list[Document],` | Declares the text-chunk documents to store. |
| 232 | `embeddings,` | Declares the embedding object used for later similarity searches. |
| 233 | `vectors: list[list[float]],` | Declares a list of float vectors matching the chunks. |
| 234 | `collection_name: str = DEFAULT_COLLECTION,` | Uses `resume_collection` unless another collection name is supplied. |
| 235 | `collection_description: str = "Uploaded resume",` | Uses “Uploaded resume” as collection metadata unless overridden. |
| 236 | `):` | Completes the function signature. |
| 237 | `"""Store documents and their pre-generated vectors directly in Chroma."""` | Documents direct storage through Chroma's collection API. |
| 238 | `try:` | Starts the storage exception boundary. |
| 239 | `vectorstore = Chroma(` | Opens or creates a persistent Chroma vector store. |
| 240 | `persist_directory=VECTOR_STORAGE_PATH,` | Uses the project-local persistent storage directory. |
| 241 | `collection_name=collection_name,` | Opens or creates the requested collection. |
| 242 | `embedding_function=embeddings,` | Associates the embedding model with the vector store. |
| 243 | `collection_metadata={"description": collection_description},` | Stores the collection description as metadata. |
| 244 | `)` | Completes the `Chroma` constructor call. |
| 246 | `ids = [` | Starts creation of stable, collection-specific chunk IDs. |
| 247 | `f"{collection_name}_{index}"` | Formats an ID from the collection name and zero-based chunk index. |
| 248 | `for index in range(len(chunks))` | Creates one ID for each chunk. |
| 249 | `]` | Completes the ID list. |
| 250 | `documents = [chunk.page_content for chunk in chunks]` | Extracts plain text from all chunks for storage. |
| 251 | `metadatas = [dict(chunk.metadata) for chunk in chunks]` | Copies each chunk's metadata into a plain dictionary. |
| 253 | `vectorstore._collection.add(` | Calls Chroma's internal collection object to add precomputed embeddings directly. |
| 254 | `ids=ids,` | Provides unique IDs for the records. |
| 255 | `embeddings=vectors,` | Supplies the already generated vectors instead of asking Chroma to embed text again. |
| 256 | `documents=documents,` | Supplies the original text for each vector. |
| 257 | `metadatas=metadatas,` | Supplies source and page metadata. |
| 258 | `)` | Completes the internal collection `add` call. |
| 260 | `stored_count = vectorstore._collection.count()` | Counts all records in the collection after insertion. |
| 262 | `logger.info(` | Begins a storage-success log call. |
| 263 | `"Stored %s vectors in Chroma collection %s",` | Defines placeholders for stored count and collection name. |
| 264 | `stored_count,` | Supplies the count of stored records. |
| 265 | `collection_name,` | Supplies the target collection name. |
| 266 | `)` | Completes the logging call. |
| 268 | `return {` | Begins the successful storage result. |
| 269 | `"success": True,` | Marks storage as successful. |
| 270 | `"vectorstore": vectorstore,` | Returns the live Chroma vector store. |
| 271 | `"stored_count": stored_count,` | Returns the total collection record count. |
| 272 | `"collection_name": collection_name,` | Returns the collection name used. |
| 273 | `}` | Completes the successful storage dictionary. |
| 275 | `except Exception as exc:` | Catches Chroma or insertion exceptions. |
| 276 | `logger.exception("Failed to store embeddings in Chroma")` | Logs storage failure details and traceback. |
| 277 | `return {` | Begins the storage-failure result. |
| 278 | `"success": False,` | Marks storage as unsuccessful. |
| 279 | `"error": str(exc),` | Converts the exception into a readable error string. |
| 280 | `"stored_count": 0,` | Reports no verified successful storage count. |
| 281 | `}` | Completes the storage-failure dictionary. |

## `delete_collection()`

| Line | Code | Explanation |
|---:|---|---|
| 284 | `def delete_collection(collection_name: str = DEFAULT_COLLECTION) -> bool:` | Defines collection deletion and always declares a Boolean return value. |
| 285 | `"""Delete a Chroma collection if it exists."""` | Documents collection deletion behavior. |
| 286 | `try:` | Starts deletion exception handling. |
| 287 | `vectorstore = Chroma(` | Opens the named Chroma collection. |
| 288 | `persist_directory=VECTOR_STORAGE_PATH,` | Uses the module's persistent storage directory. |
| 289 | `collection_name=collection_name,` | Selects the collection to delete. |
| 290 | `)` | Completes the `Chroma` constructor call. |
| 291 | `vectorstore.delete_collection()` | Deletes the collection and its persisted records. |
| 292 | `return True` | Reports successful deletion to the caller. |
| 293 | `except Exception as exc:` | Catches missing-collection and other deletion errors. |
| 294 | `logger.exception("Failed to delete collection %s", collection_name)` | Logs the collection name and full exception traceback. |
| 295 | `return False` | Reports unsuccessful deletion. |

## `get_vectorstore()`

| Line | Code | Explanation |
|---:|---|---|
| 298 | `def get_vectorstore(collection_name: str = DEFAULT_COLLECTION):` | Defines a helper that reopens an existing collection. |
| 299 | `"""Open an existing Chroma collection."""` | Documents that this function returns an opened vector store. |
| 300 | `return Chroma(` | Constructs and returns a Chroma client object. |
| 301 | `persist_directory=VECTOR_STORAGE_PATH,` | Reads the collection from persistent project storage. |
| 302 | `collection_name=collection_name,` | Opens the requested collection name. |
| 303 | `embedding_function=get_embeddings(),` | Supplies the same embedding model used when the collection was created. |
| 304 | `)` | Completes the `Chroma` constructor call. |

## Important behavior notes

- **Duplicate IDs:** `store_in_chroma()` uses IDs such as `resume_collection_0`, `resume_collection_1`, and so on. Re-ingesting into the same collection may replace records that share those IDs rather than create a separate set.
- **Internal Chroma API:** `_collection.add(...)` and `_collection.count()` access Chroma internals. They are functional for the current implementation, but a future LangChain/Chroma version may change the internal API.
- **Unsupported format:** A file name without `.pdf`, `.docx`, or `.txt` raises `ValueError`.
- **PDF limitations:** Scanned or image-only PDFs may produce no text because extraction depends on an embedded text layer or OCR support.
- **Failure dictionaries:** Extraction and processing failures are returned in dictionaries instead of being raised for the top-level ingestion workflow.
- **Persistent storage:** Chroma data is stored in `chroma_db/` next to [`rag.py`](rag.py).
