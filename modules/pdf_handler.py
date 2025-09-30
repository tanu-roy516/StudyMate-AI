# modules/pdf_handler.py

import os, json
from typing import Tuple,List
from pypdf import PdfReader
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
import streamlit as st

@st.cache_resource
def build_or_load_vectorstore(
    pdf_path: str,
    persist_root: str = "vectorstore",
    force_rebuild: bool = False,
    chunk_size: int = 1000,
    chunk_overlap: int = 300
) -> Tuple[FAISS, str, bool]:
    """
    Build or load a FAISS index for the given PDF.
    Uses modification time (mtime) to detect changes.
    Returns: (vectorstore, index_dir, rebuilt_flag)
    """

    os.makedirs(persist_root, exist_ok=True)

    # Unique folder per filename (safer than hashing whole file every time)
    key = os.path.splitext(os.path.basename(pdf_path))[0]
    index_dir = os.path.join(persist_root, key)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

    # Path for metadata (stores last modified time)
    meta_file = os.path.join(index_dir, "meta.json")
    current_mtime = os.path.getmtime(pdf_path)

    # If index exists, check timestamp
    if os.path.exists(index_dir) and not force_rebuild:
        if os.path.exists(meta_file):
            with open(meta_file, "r") as f:
                meta = json.load(f)
            if meta.get("mtime") == current_mtime:
                # ✅ File unchanged → just load FAISS
                return (
                    FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True),
                    index_dir,
                    False)

    # Otherwise → process PDF again
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    for i, d in enumerate(docs):
        d.metadata["page"] = i

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)

    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(index_dir)

    # Save metadata with modification time
    with open(meta_file, "w") as f:
        json.dump({"mtime": current_mtime}, f)

    return vs, index_dir, True

def doc_count_pages(pdf_path: str) -> int:
    return len(PdfReader(pdf_path).pages)

def parse_page_spec(spec: str, total_pages: int) -> List[int]:
    """
    '1-3,5' -> [0,1,2,4] (0-based, clamped to doc length)
    """
    pages = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a), int(b)
            for i in range(a, b + 1):
                if 1 <= i <= total_pages:
                    pages.add(i - 1)
        else:
            i = int(part)
            if 1 <= i <= total_pages:
                pages.add(i - 1)
    return sorted(pages)

def extract_pages_text(pdf_path: str, page_spec: str) -> str:
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    idxs = parse_page_spec(page_spec, len(docs))
    if not idxs:
        return ""
    return "\n\n".join(docs[i].page_content for i in idxs)

def format_docs_with_pages(docs) -> str:
     return "\n\n".join(f"[p.{d.metadata.get('page',0)+1}] {d.page_content}" for d in docs)