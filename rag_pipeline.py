"""
Reusable RAG pipeline refactored from RAG_Notebook.ipynb.

The original notebook's retrieval/generation settings are preserved:
- PDF extraction: pypdf, extraction_mode="layout"
- Whitespace normalization: re.sub(r"\s+", " ", text).strip()
- Chunk size: 1000
- Chunk overlap: 200
- Separators: ["\n\n", "\n", " ", ""]
- Embeddings: models/gemini-embedding-001
- Vector store: LangChain FAISS
- Retrieval: similarity search, k=3
- LLM: openai/gpt-oss-120b via Groq
- Temperature: 0.3
- Original prompt wording is preserved

The added build_rag_pipeline() and ask_question() functions make the
same pipeline reusable from Streamlit and RAGAS.
"""

import os
import re

from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# Match the notebook's environment setup.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
load_dotenv(override=True)


# ---------------------------------------------------------------------
# 1. PDF loading
# ---------------------------------------------------------------------

def load_pdf(pdf_path):
    """Read a PDF and return one LangChain Document per page."""
    reader = PdfReader(pdf_path)
    documents = []

    for page_number, page in enumerate(reader.pages):
        text = page.extract_text(extraction_mode="layout") or ""
        text = re.sub(r"\s+", " ", text).strip()

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": pdf_path,
                    "page": page_number + 1
                }
            )
        )

    return documents


# ---------------------------------------------------------------------
# 2. Document chunking
# ---------------------------------------------------------------------

def split_documents(documents):
    """Split page documents using the notebook's original settings."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)
    return chunks


# ---------------------------------------------------------------------
# 3. Gemini embeddings
# ---------------------------------------------------------------------

def initialize_embeddings():
    """Initialize the same Gemini embedding model used in the notebook."""
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )


# ---------------------------------------------------------------------
# 4. FAISS vector database
# ---------------------------------------------------------------------

def create_vector_db(chunks, embeddings):
    """Create the FAISS vector database using LangChain."""
    vector_db = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vector_db


# ---------------------------------------------------------------------
# 5. Retrieval
# ---------------------------------------------------------------------

def search_documents(query, vector_db, k=3):
    """Direct FAISS similarity search; default top-k remains 3."""
    results = vector_db.similarity_search(query, k=k)
    return results


def get_retriever(vector_db):
    """Create the same LangChain similarity retriever as the notebook."""
    retriever = vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )
    return retriever


def retrieve_documents(query, retriever):
    """Retrieve relevant chunks for a question."""
    results = retriever.invoke(query)
    return results


# ---------------------------------------------------------------------
# 6. Groq LLM and original prompt
# ---------------------------------------------------------------------

def initialize_llm():
    """Initialize the same Groq-hosted model and temperature."""
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.3
    )
    return llm


def create_prompt():
    """Return the original notebook prompt without changing its wording."""
    prompt = ChatPromptTemplate.from_template("""
    Answer the question using only the provided context.
    If the answer is not available in the context, say
    "I don't know based on the provided document."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)
    return prompt


# ---------------------------------------------------------------------
# 7. Context formatting and answer generation
# ---------------------------------------------------------------------

def format_documents(docs):
    """Combine retrieved chunks into the context string."""
    context = "\n\n".join(
        doc.page_content for doc in docs
    )
    return context


def run_rag_query(question, retriever, prompt, llm):
    """
    Run retrieval and generation once.

    Returns answer plus retrieved contexts and metadata. The additional
    fields are required for RAGAS evaluation and source display in Streamlit.
    They do not change the retrieval or generation steps.
    """
    docs = retriever.invoke(question)
    context = format_documents(docs)

    messages = prompt.invoke({
        "context": context,
        "question": question
    })

    response = llm.invoke(messages)

    return {
        "answer": response.content,
        "contexts": [doc.page_content for doc in docs],
        "sources": [doc.metadata for doc in docs]
    }


def create_rag_chain(retriever, prompt, llm):
    """
    Preserve the notebook's original interface:
        rag_chain(question) -> answer string
    """
    def rag_pipeline(question):
        result = run_rag_query(question, retriever, prompt, llm)
        return result["answer"]

    return rag_pipeline


# ---------------------------------------------------------------------
# 8. One-call setup for Streamlit and evaluation scripts
# ---------------------------------------------------------------------

def build_rag_pipeline(pdf_path):
    """
    Build the complete pipeline for one PDF.

    pdf_path is a local PDF path, matching the notebook's original input.
    For Streamlit, save the uploaded PDF to a temporary file and pass its
    path here; this also keeps source metadata as a simple path string.
    """
    documents = load_pdf(pdf_path)
    chunks = split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks were extracted from the PDF.")

    embeddings = initialize_embeddings()
    vector_db = create_vector_db(chunks, embeddings)
    retriever = get_retriever(vector_db)
    llm = initialize_llm()
    prompt = create_prompt()

    rag_chain = create_rag_chain(retriever, prompt, llm)

    return {
        "documents": documents,
        "chunks": chunks,
        "embeddings": embeddings,
        "vector_db": vector_db,
        "retriever": retriever,
        "llm": llm,
        "prompt": prompt,
        "rag_chain": rag_chain
    }


def ask_question(question, pipeline):
    """
    Ask a question and return structured output for Streamlit/RAGAS:
    answer, retrieved contexts, and source metadata.
    """
    return run_rag_query(
        question=question,
        retriever=pipeline["retriever"],
        prompt=pipeline["prompt"],
        llm=pipeline["llm"]
    )


if __name__ == "__main__":
    print("rag_pipeline.py imported successfully.")
    print("Set GOOGLE_API_KEY and GROQ_API_KEY, then call:")
    print("pipeline = build_rag_pipeline('sample.pdf')")
    print("result = ask_question('Your question', pipeline)")
