# modules/utils.py

from langchain_google_genai import ChatGoogleGenerativeAI 
from typing import List
from pydantic import BaseModel, RootModel
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from modules.pdf_handler import build_or_load_vectorstore 

def summarize_text(llm: ChatGoogleGenerativeAI, text: str, focus: str = "main ideas", words: int = 150) -> str:
    if not text.strip():
        return "No text provided."
    prompt = (
        f"Summarize in ~{words} words focusing on {focus}. "
        "Use short bullets where helpful.\n\nTEXT:\n" + text
    )
    return llm.invoke(prompt).content


# Define schema with Pydantic v2
class QA(BaseModel):
    question: str
    answer: str


class QAPairs(RootModel[List[QA]]):
    pass


def generate_pdf_qa(
    pdf_path: str,
    query: str,
    n_per_chunk: int = 3,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
):
    """
    Generate question-answer pairs from a PDF using embeddings and Google Gemini.
    Ensures output is valid JSON via Pydantic + JsonOutputParser.
    Returns a list of dicts: [{'question': ..., 'answer': ...}, ...]
    """

    # Load or build vectorstore
    vs, _, _ = build_or_load_vectorstore(pdf_path)

    # Retrieve relevant documents
    docs = vs.similarity_search(query, k=5)
    print(f"Retrieved {len(docs)} chunks")
    for d in docs:
        print(d.page_content[:200])  # preview first 200 chars

    text = "\n\n".join(d.page_content for d in docs)

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_text(text)
    print(f"Number of chunks: {len(chunks)}")

    # Initialize LLM + parser
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    parser = JsonOutputParser(pydantic_object=QAPairs)

    # Define structured prompt
    prompt = PromptTemplate(
    template="""
    You are an assistant that generates high-quality study questions and answers.

    {format_instructions}

    Given the text below, do the following:
    1. Generate exactly {n_per_chunk} clear, concise, factual questions.
    2. Each question must be answerable from the text, phrased as proper natural-language questions.
    3. Provide short, direct answers.
    4. Avoid copying entire sentences from the text.

    Text:
    {chunk}
    """,
    input_variables=["chunk", "n_per_chunk"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

    chain = prompt | llm | parser

    qa_pairs: List[QA] = []

    for idx, chunk in enumerate(chunks):
        try:
            result = chain.invoke({"chunk": chunk, "n_per_chunk": n_per_chunk})
            print(f"[DEBUG] Chunk {idx} returned type: {type(result)}")

            if isinstance(result, QAPairs):  # ✅ Pydantic RootModel
                qa_pairs.extend(result.root)
            elif isinstance(result, list):   # fallback: plain list of QA
                qa_pairs.extend(result)
            else:
                raise TypeError(f"Unexpected result type: {type(result)}")

        except Exception as e:
            print(f"⚠️ Error on chunk {idx}: {e}")
            # Fallback: at least one QA from first sentence
            first_sentence = chunk.split(".")[0].strip()
            if first_sentence:
                qa_pairs.append(QA(question=first_sentence + "?", answer=first_sentence))

    # Normalize into list of dicts
    return [qa.model_dump() if isinstance(qa, QA) else qa for qa in qa_pairs]














