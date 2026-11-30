import hashlib
import os
import tempfile
from pathlib import Path

import streamlit as st

# On Streamlit Community Cloud, add these keys under App -> Settings -> Secrets.
# Locally, rag_pipeline.py loads them from the project's .env file.
try:
    for key in ("GOOGLE_API_KEY", "GROQ_API_KEY"):
        value = st.secrets.get(key)
        if value:
            os.environ[key] = value
except Exception:
    # Local execution may not have a Streamlit secrets file.
    pass

from rag_pipeline import build_rag_pipeline, ask_question


st.set_page_config(
    page_title="RAG-Based Intelligent Document Assistant",
    page_icon="📄",
    layout="wide",
)

st.title("📄 RAG-Based Intelligent Document Assistant")
st.write(
    "Upload a PDF and ask questions. Answers are generated using the "
    "retrieved content from your document."
)

# Keep the built vector store in this user's session so ordinary Streamlit
# reruns do not re-embed the same PDF.
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None
if "processed_file_id" not in st.session_state:
    st.session_state.processed_file_id = None
if "processed_file_name" not in st.session_state:
    st.session_state.processed_file_name = None

uploaded_file = st.file_uploader(
    "Upload a PDF document",
    type=["pdf"],
    help="Text-based PDFs are supported. Scanned PDFs may require OCR.",
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_id = hashlib.sha256(file_bytes).hexdigest()

    st.caption(f"Selected file: {uploaded_file.name}")

    if st.session_state.processed_file_id != file_id:
        st.session_state.rag_pipeline = None
        st.session_state.processed_file_id = None
        st.session_state.processed_file_name = None

    if st.button("Process PDF", type="primary"):
        missing_keys = [
            key for key in ("GOOGLE_API_KEY", "GROQ_API_KEY")
            if not os.getenv(key)
        ]

        if missing_keys:
            st.error(
                "Missing API key(s): "
                + ", ".join(missing_keys)
                + ". Add them to your local .env file or Streamlit Secrets."
            )
        elif not file_bytes:
            st.error("The uploaded PDF is empty.")
        else:
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb", suffix=".pdf", delete=False
                ) as temp_file:
                    temp_file.write(file_bytes)
                    temp_path = temp_file.name

                with st.spinner(
                    "Reading PDF, generating embeddings, and building FAISS index..."
                ):
                    pipeline = build_rag_pipeline(temp_path)

                if not pipeline.get("chunks"):
                    raise ValueError(
                        "No readable text was extracted from this PDF. "
                        "If it is scanned, OCR is required."
                    )

                st.session_state.rag_pipeline = pipeline
                st.session_state.processed_file_id = file_id
                st.session_state.processed_file_name = uploaded_file.name
                st.success(
                    f"PDF processed successfully: {uploaded_file.name} "
                    f"({len(pipeline['documents'])} pages, "
                    f"{len(pipeline['chunks'])} chunks)."
                )

            except Exception as exc:
                st.session_state.rag_pipeline = None
                st.session_state.processed_file_id = None
                st.session_state.processed_file_name = None
                st.error(f"Could not process this PDF: {exc}")
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

if st.session_state.rag_pipeline is not None:
    st.divider()
    st.subheader("Ask a question")

    with st.form("question_form"):
        question = st.text_area(
            "Your question",
            placeholder="Example: What are the three properties of the CAP theorem?",
            height=90,
        )
        submitted = st.form_submit_button("Get answer", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Enter a question before submitting.")
        else:
            try:
                with st.spinner("Retrieving relevant passages and generating an answer..."):
                    result = ask_question(
                        question.strip(),
                        st.session_state.rag_pipeline,
                    )

                st.subheader("Answer")
                st.markdown(result["answer"])

                st.subheader("Sources")
                seen_sources = set()
                for source in result["sources"]:
                    page = source.get("page", "Unknown")
                    source_key = (st.session_state.processed_file_name, page)
                    if source_key not in seen_sources:
                        st.write(
                            f"- **{st.session_state.processed_file_name}** — "
                            f"page {page}"
                        )
                        seen_sources.add(source_key)

                with st.expander("View retrieved context"):
                    for index, context in enumerate(result["contexts"], start=1):
                        st.markdown(f"**Retrieved chunk {index}**")
                        st.write(context)
                        if index < len(result["contexts"]):
                            st.divider()

            except Exception as exc:
                st.error(f"Could not generate an answer: {exc}")

elif uploaded_file is None:
    st.info("Upload a PDF to begin.")
else:
    st.info("Select **Process PDF** to build the document search index.")

st.caption(
    "This is a document-grounded assistant, not a general-purpose search engine. "
    "Verify important answers against the cited PDF pages."
)
