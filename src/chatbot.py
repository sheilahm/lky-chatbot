"""
CLI chat loop: hybrid retrieval (dense + BM25) -> persona prompt -> LLM.

Usage:
    python src/chatbot.py
"""
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from anthropic import Anthropic

from persona_prompt import build_prompt

load_dotenv()

PERSIST_DIR = "./chroma_db"
TOP_K = 5


def load_retriever():
    embeddings = SentenceTransformerEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    vectordb = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    dense_retriever = vectordb.as_retriever(search_kwargs={"k": TOP_K})

    all_docs = vectordb.get()
    # Reconstruct Document objects for BM25 from stored texts/metadatas
    from langchain_core.documents import Document

    docs = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(all_docs["documents"], all_docs["metadatas"])
    ]
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = TOP_K

    return EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever], weights=[0.6, 0.4]
    )


def format_context(chunks) -> str:
    parts = []
    for c in chunks:
        meta = c.metadata
        parts.append(
            f"[{meta.get('source', 'unknown')}, {meta.get('date', 'unknown')}]\n"
            f"{c.page_content}"
        )
    return "\n\n---\n\n".join(parts)


def answer(question: str, retriever, client: Anthropic) -> str:
    chunks = retriever.invoke(question)
    if not chunks:
        context = "(no relevant passages retrieved)"
    else:
        context = format_context(chunks)

    prompt = build_prompt(context=context, question=question)
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in response.content if b.type == "text")

    sources = sorted(
        {f"{c.metadata.get('source')} ({c.metadata.get('date')})" for c in chunks}
    )
    if sources:
        text += "\n\n[Sources retrieved: " + "; ".join(sources) + "]"
    return text


def main():
    print("LKY persona chatbot — simulation for educational use. Type 'exit' to quit.\n")
    retriever = load_retriever()
    client = Anthropic()

    while True:
        q = input("You: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        print("\nLKY (simulated):", answer(q, retriever, client), "\n")


if __name__ == "__main__":
    main()
