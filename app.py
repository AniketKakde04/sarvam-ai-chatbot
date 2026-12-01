import io
import os

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from sarvamai import SarvamAI

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag import delete_collection, ingest_file

from database import save_message, get_messages

load_dotenv()

api_key = os.getenv("SARVAM_API_KEY")
model_name = os.getenv("SARVAM_MODEL", "sarvam-105b-conversations")

embedding_model_name = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

chroma_directory = os.path.join(os.path.dirname(__file__), "chroma_db")

st.set_page_config(page_title="Resume RAG Chatbot", page_icon="📄")
st.title("Resume RAG Chatbot")
st.caption("Ask questions grounded in the uploaded resume")

if not api_key:
    st.error("Missing SARVAM_API_KEY. Add it to the .env file.")

client = SarvamAI(api_subscription_key=api_key) if api_key else None


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=embedding_model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_uploaded_resume(uploaded_file) -> list[Document]:
    file_name = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    if file_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        documents = []
        for index, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": uploaded_file.name, "page": index + 1},
                    )
                )
        return documents

    if file_name.endswith(".docx"):
        try:
            from docx import Document as DocxDocument
        except ImportError:
            st.error("Install python-docx (`pip install python-docx`) and restart the app.")
            return []

        doc = DocxDocument(io.BytesIO(file_bytes))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return (
            [Document(page_content=text, metadata={"source": uploaded_file.name})]
            if text
            else []
        )

    text = file_bytes.decode("utf-8", errors="ignore").strip()
    return (
        [Document(page_content=text, metadata={"source": uploaded_file.name})]
        if text
        else []
    )


def reset_vector_store():
    existing_store = st.session_state.get("vector_store")
    if existing_store is not None:
        try:
            existing_store.delete_collection()
        except Exception:
            pass
        st.session_state.vector_store = None


def build_vector_store(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=300,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        return None

    embeddings = get_embeddings()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=chroma_directory,
        collection_name="resume_collection",
    )
    return vector_store


def extract_sarvam_text(message):
    content = getattr(message, "content", None)

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            else:
                text = getattr(item, "text", None) or getattr(item, "content", None)
                if text:
                    parts.append(str(text))
        if parts:
            return "\n".join(parts).strip()

    if isinstance(content, dict):
        text = content.get("text") or content.get("content")
        if text:
            return str(text).strip()

    for field in ("refusal",):
        text = getattr(message, field, None)
        if isinstance(text, str) and text.strip():
            return text.strip()

    return ""


with st.sidebar:
    st.header("Resume")
    uploaded_resume = st.file_uploader(
        "Upload a resume",
        type=["txt", "pdf", "docx"],
        help="Supported formats: TXT, PDF, and DOCX",
    )

    if uploaded_resume is not None:
        resume_signature = f"{uploaded_resume.name}:{uploaded_resume.size}"

        if st.session_state.get("resume_signature") != resume_signature:
            with st.spinner("Loading resume and building vector database..."):
                try:
                    delete_collection("resume_collection")
                    result = ingest_file(
                        file_name=uploaded_resume.name,
                        file_bytes=uploaded_resume.getvalue(),
                        collection_name="resume_collection",
                        collection_description="Uploaded resume",
                    )

                    if not result["success"]:
                        st.warning(result["error"])
                    else:
                        st.session_state.vector_store = result["vectorstore"]
                        st.session_state.resume_signature = resume_signature
                        st.session_state.ingestion_result = result
                        st.success(
                            f"Indexed {result['file_name']}: "
                            f"{result['chunk_count']} chunks, "
                            f"{result['embedding_count']} embeddings, "
                            f"{result['embedding_dimension']} dimensions, "
                            f"{result['stored_count']} vectors stored"
                        )
                        with st.expander("Embedding and storage check"):
                            st.write("First embedding vector preview:")
                            st.code(str(result["first_vector_preview"]))
                            st.write("First text chunk:")
                            st.text(result["preview"])
                        with st.expander("Full extracted resume text"):
                            st.text(result["full_text"][:10000])
                except Exception as exc:
                    st.error(f"Could not process the resume: {exc}")

    if st.session_state.get("resume_signature"):
        st.caption("Resume is ready for questions")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = get_messages()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


user_input = st.chat_input("Ask a question...")

if user_input:
    st.chat_message("user").write(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})
    save_message("user", user_input)

    vector_store = st.session_state.get("vector_store")

    if client is None:
        ai_reply = "The SARVAM_API_KEY is missing. Add it to the .env file and restart the app."
    else:
        try:
            recent_history = st.session_state.messages[-7:-1]

            if vector_store is None:
                system_prompt = (
                    "You are a helpful conversational assistant. "
                    "Answer general questions directly and naturally. "
                    "Do not mention resume context or say to upload a resume "
                    "unless the user explicitly asks a resume-related question."
                )
                messages = [
                    {"role": "system", "content": system_prompt},
                    *[
                        message for message in recent_history
                        if message["role"] in ("user", "assistant")
                    ],
                    {"role": "user", "content": user_input},
                ]
            else:
                if any(term in user_input.lower() for term in ("who is", "what is my name", "candidate name", "name of")):
                    collection = vector_store._collection
                    stored = collection.get(include=["documents", "metadatas"])
                    documents = stored.get("documents", [])
                    retrieved = [
                        (Document(page_content=text, metadata=metadata or {}), 0.0)
                        for text, metadata in zip(documents, stored.get("metadatas", []))
                        if text
                    ]
                else:
                    retrieved = vector_store.similarity_search_with_score(user_input, k=5)

                context = "\n\n".join(
                    f"[Resume excerpt {index + 1}]\n{document.page_content.strip()}"
                    for index, (document, score) in enumerate(retrieved)
                    if document.page_content.strip()
                )

                if not context:
                    context = "No relevant resume information was found."

                with st.expander("Retrieved resume excerpts and scores"):
                    for index, (document, score) in enumerate(retrieved, start=1):
                        st.markdown(f"**Excerpt {index} — distance: {score:.4f}**")
                        st.write(document.page_content.strip())

                system_prompt = (
                    "You are a resume information extractor. "
                    "Read all retrieved resume excerpts before answering. "
                    "If the requested information appears in any excerpt, answer it directly "
                    "and include the relevant excerpt number. "
                    "Do not say 'The resume does not mention this' when an answer is present. "
                    "If no excerpt supports the answer, say 'The resume does not mention this.' "
                    "Never use outside knowledge or invent resume details. "
                    "Do not include analysis or reasoning steps. "
                    "Return only the final concise answer, with no hidden reasoning."
                )

                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"User question: {user_input}\n\n"
                            "Retrieved resume excerpts:\n"
                            f"{context}\n\n"
                            "Answer the user question using only the retrieved resume excerpts. "
                            "Return the direct answer and cite the relevant excerpt number(s). "
                            "Do not include reasoning steps or information from outside the excerpts."
                        ),
                    },
                ]

            response = client.chat.completions(
                model=model_name,
                messages=messages,
                temperature=0.0,
                max_tokens=400,
            )

            message = response.choices[0].message
            finish_reason = getattr(response.choices[0], "finish_reason", None)
            st.caption(f"finish_reason: {finish_reason}")

            ai_reply = extract_sarvam_text(message)

            if not ai_reply:
                ai_reply = "The model returned no final answer text. Please try again."
                with st.expander("Raw Sarvam response"):
                    st.json(response.model_dump())
        except Exception as exc:
            ai_reply = f"Could not answer the question: {exc}"

    st.chat_message("assistant").write(ai_reply)
    st.session_state.messages.append({"role": "assistant", "content": ai_reply})
    save_message("assistant", ai_reply)

    with st.sidebar:
        st.header("Sarvam API Test")
        if st.button("Test normal conversation"):
            if client is None:
                st.error("SARVAM_API_KEY is missing.")
            else:
                with st.spinner("Testing Sarvam API..."):
                    try:
                        test_response = client.chat.completions(
                            model=model_name,
                            messages=[
                                {
                                    "role": "system",
                                    "content": "Reply briefly and clearly.",
                                },
                                {
                                    "role": "user",
                                    "content": "Say hello and confirm that the API is working.",
                                },
                            ],
                            temperature=0.1,
                            max_tokens=100,
                        )

                        test_message = test_response.choices[0].message
                        test_text = extract_sarvam_text(test_message)

                        if test_text:
                            st.success("Sarvam API is working")
                            st.write(test_text)
                        else:
                            st.warning("Sarvam returned a response but no text content.")
                            st.json(test_response.model_dump())
                    except Exception as exc:
                        st.error(f"Sarvam API test failed: {exc}")