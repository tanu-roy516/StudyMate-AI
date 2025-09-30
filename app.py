# app.py
import asyncio
# ✅ Fix: Ensure event loop for Streamlit thread
try:
    asyncio.get_running_loop()
except RuntimeError:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

import os, time
import streamlit as st
import random
import pandas as pd

from config import GOOGLE_API_KEY  # ensures .env is loaded

from langchain_google_genai import ChatGoogleGenerativeAI

from modules.pdf_handler import (
    build_or_load_vectorstore, doc_count_pages,
    extract_pages_text
)
from modules.qa_chain import build_qa_chain
from modules.utils import summarize_text
from modules.utils import generate_pdf_qa

st.set_page_config(page_title="PDF Q&A + Summarizer + Flashcards", layout="wide")
st.title("📘 StudyMate-AI(PDF Q&A + Summarizer + Revision Q&A)")

# Sidebar: model & knobs
with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Chat model", ["gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite"], index=0)
    retriever_k = st.slider("Retriever top-k", 2, 8, 4)

uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded:
    os.makedirs("data", exist_ok=True)
    pdf_path = os.path.join("data", uploaded.name)
    
    # Only overwrite if content actually changed
    new_bytes = uploaded.read()
    if not os.path.exists(pdf_path) or open(pdf_path, "rb").read() != new_bytes:
        with open(pdf_path, "wb") as f:
            f.write(new_bytes)

    st.success(f"Saved: {pdf_path}")
    num_pages = doc_count_pages(pdf_path)
    st.caption(f"Pages detected: {num_pages}")

    with st.spinner("Building/Loading vector store…"):
        vs, idx_dir, rebuilt = build_or_load_vectorstore(pdf_path, force_rebuild=False)
    st.caption(f"Vector index: {idx_dir}")
    if rebuilt:
        st.info("🔄 Vector store was rebuilt (PDF updated).")
    else:
        st.success("✅ Reused existing vector store.")

    # Build QA chain + a naked LLM for other tasks
    qa_chain, retriever = build_qa_chain(vs, k=retriever_k, model_name=model_name)
    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)

    tab1, tab2, tab3 = st.tabs(["❓ Ask the PDF", "📝 Summarize", "🧠 Revision Questions"])

    with tab1:
        q = st.text_input("Your question about the PDF")
        if st.button("Get answer", type="primary") and q:
            with st.spinner("Thinking…"):
                # Get final answer
                answer = qa_chain.invoke(q)

                # Debug: Show retrieved docs
                retrieved_docs = retriever.get_relevant_documents(q)

            # Show final answer
            st.subheader("💡 Answer")
            st.write(answer)

            # # Show retrieved context (for debugging)
            # if retrieved_docs:
            #     st.subheader("🔎 Retrieved Context (debug)")
            #     for d in retrieved_docs:
            #         st.write(f"[p.{d.metadata.get('page',0)+1}] {d.page_content[:500]}...")  # show first 500 chars


    with tab2:
        st.markdown("Summarize any **pages** or paste text.")
        colA, colB = st.columns(2)
        with colA:
            page_spec = st.text_input("Pages to summarize (e.g., 1-3,5)", value="1")
            if st.button("Summarize selected pages"):
                text = extract_pages_text(pdf_path, page_spec)
                if not text:
                    st.warning("No pages matched. Check the range.")
                else:
                    with st.spinner("Summarizing…"):
                        out = summarize_text(llm, text, focus="the key points", words=180)
                    st.write(out)
        with colB:
            pasted = st.text_area("Or paste any text chunk")
            if st.button("Summarize pasted text"):
                with st.spinner("Summarizing…"):
                    out = summarize_text(llm, pasted, focus="the main ideas", words=150)
                st.write(out)

    with tab3:
        st.header("📚 Q&A for Revision")

        topic = st.text_input("Topic or query for Q&A generation")

        if st.button("Generate Q&A"):
            if not topic.strip():
                st.warning("Enter a topic first.")
            else:
                with st.spinner("Generating Q&A…"):
                    # Use the utils function to generate Q&A pairs
                    qa_pairs = generate_pdf_qa(pdf_path, topic, n_per_chunk=3)

                if not qa_pairs:
                    st.info("No Q&A generated. Try a different topic or check the PDF content.")
                else:
                    for i, qa in enumerate(qa_pairs, 1):
                        st.markdown(f"**Q{i}: {qa.get('question','')}**")
                        st.markdown(f"**A{i}: {qa.get('answer','')}**")
                        st.markdown("---")

                    # Optional: CSV download
                    import pandas as pd
                    df = pd.DataFrame(qa_pairs)
                    st.download_button(
                        "Download Q&A CSV",
                        df.to_csv(index=False).encode("utf-8"),
                        file_name="qa_revision.csv",
                        mime="text/csv"
                    )

else:
    st.info("Upload a PDF to begin.")
