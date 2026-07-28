"""
Ingest source documents into a Chroma vector store.

Expected input file format (see data/sample_corpus/example_format.txt):

    SOURCE: <name>
    DATE: <YYYY-MM-DD or YYYY>
    VENUE: <e.g. National Day Rally>
    TOPIC: <comma-separated tags>

    <body text>

Usage:
    python src/ingest.py --corpus_dir data/corpus --persist_dir ./chroma_db
"""
import argparse
import os
import re
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from tqdm import tqdm

HEADER_RE = re.compile(
    r"SOURCE:\s*(?P<source>.*)\n"
    r"DATE:\s*(?P<date>.*)\n"
    r"VENUE:\s*(?P<venue>.*)\n"
    r"TOPIC:\s*(?P<topic>.*)\n\n"
    r"(?P<body>.*)",
    re.DOTALL,
)


def parse_file(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    m = HEADER_RE.match(text)
    if not m:
        # No header found — treat whole file as body with filename as source
        return {
            "source": path.stem,
            "date": "unknown",
            "venue": "unknown",
            "topic": "unknown",
            "body": text,
        }
    return m.groupdict()


def build_documents(corpus_dir: Path) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " "],
    )
    docs = []
    files = sorted(corpus_dir.glob("*.txt"))
    if not files:
        raise SystemExit(
            f"No .txt files found in {corpus_dir}. Add source documents first — "
            f"see data/sample_corpus/example_format.txt for the expected format."
        )
    for path in tqdm(files, desc="Parsing corpus"):
        meta = parse_file(path)
        chunks = splitter.split_text(meta["body"])
        for i, chunk in enumerate(chunks):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "source": meta["source"].strip(),
                        "date": meta["date"].strip(),
                        "venue": meta["venue"].strip(),
                        "topic": meta["topic"].strip(),
                        "file": path.name,
                        "chunk_id": i,
                    },
                )
            )
    return docs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus_dir", default="data/corpus")
    parser.add_argument("--persist_dir", default="./chroma_db")
    parser.add_argument(
        "--embedding_model",
        default=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
    )
    args = parser.parse_args()

    corpus_dir = Path(args.corpus_dir)
    docs = build_documents(corpus_dir)
    print(f"Built {len(docs)} chunks from {corpus_dir}")

    embeddings = SentenceTransformerEmbeddings(model_name=args.embedding_model)
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_dir=args.persist_dir,
    )
    print(f"Vector store persisted to {args.persist_dir}")


if __name__ == "__main__":
    main()
