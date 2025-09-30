# modules/qa_chain.py

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


def build_qa_chain(vectorstore, k: int = 4, model_name: str = "gemini-2.5-flash"):
    """
    Build a retrieval-augmented QA chain using similarity search.
    - vectorstore: FAISS or any LangChain-compatible vectorstore
    - k: number of top results to retrieve
    - model_name: Gemini model to use
    """

    # Retriever with similarity search (top-k most relevant results)
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )

    # Prompt to guide the LLM
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant. "
         "Use ONLY the provided context to answer the user’s question. "
         "If the context does not contain the answer, reply: 'I couldn’t find that in the document.' "
         "Always include supporting page numbers like [p.12]. "
         "Do NOT use outside knowledge."),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}")
    ])

    # Format retrieved docs for the LLM
    def format_docs(docs):
        return "\n\n".join(f"[p.{d.metadata.get('page',0)+1}] {d.page_content}" for d in docs)

    # LLM setup
    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)

    # Full chain: retrieve -> format -> prompt -> LLM -> output string
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, retriever

