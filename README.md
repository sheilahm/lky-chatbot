# "What Would Lee Kuan Yew Do?" — RAG Persona Chatbot

A retrieval-augmented chatbot that answers questions in the style and
reasoning of Lee Kuan Yew, grounded in his actual speeches, memoirs, and
interviews via RAG (not fine-tuned free generation).

> **Disclaimer**: This is an educational/research simulation. Responses are
> AI-generated approximations grounded in retrieved source text, not verified
> statements by the real person. The bot is instructed to explicitly flag
> when it is inferring a view rather than quoting a documented one.

## Architecture

```
Source corpus (speeches, memoirs, interviews)
        │
        ▼
Ingestion (chunk + tag metadata: date, source, topic)
        │
        ▼
Embeddings → Vector store (Chroma)
        │
        ▼
Retriever (hybrid: dense + keyword) ──┐
                                       ▼
                          Persona system prompt + LLM
                                       │
                                       ▼
                    Grounded response with citations
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your ANTHROPIC_API_KEY or OPENAI_API_KEY
```

### 1. Add your corpus

Drop `.txt` files into `data/corpus/` — one file per speech/chapter/article.
See `data/sample_corpus/` for the expected format (a placeholder example;
replace with real source material — National Day Rally transcripts,
Hansard parliamentary records, memoir excerpts, etc. Check licensing before
redistributing full texts in a public repo; many official transcripts are
under Singapore government copyright).

### 2. Build the index

```bash
python src/ingest.py --corpus_dir data/corpus --persist_dir ./chroma_db
```

### 3. Run the chatbot

```bash
python src/chatbot.py
# or, for a web UI:
streamlit run app.py
```

### 4. Run evals

```bash
python src/eval.py
```

## Design notes

- **Chunking**: paragraph/section-level, not fixed-token, to preserve
  argument coherence across his rhetorical build-up style.
- **Retrieval**: hybrid dense (embeddings) + BM25 keyword search, since
  users often ask about specific named policies (CPF, bilingual policy)
  where exact terms matter more than semantic similarity alone.
- **Groundedness over fluency**: the system prompt requires citation of
  source + year for substantive claims, and requires the model to flag
  inference explicitly rather than inventing quotes.
- **Eval axes**: faithfulness (claims trace to retrieved chunks),
  retrieval precision/recall against a labeled test set, style fidelity,
  and hallucination rate on out-of-corpus adversarial questions.

## Repo structure

```
lky-chatbot/
├── data/
│   ├── corpus/            # add your real source texts here (gitignored)
│   └── sample_corpus/     # placeholder example showing expected format
├── src/
│   ├── ingest.py          # chunk, embed, build vector store
│   ├── persona_prompt.py  # system prompt template
│   ├── chatbot.py         # CLI RAG chat loop
│   └── eval.py            # faithfulness + retrieval eval harness
├── tests/
│   └── test_questions.json
├── app.py                 # optional Streamlit UI
├── requirements.txt
└── .env.example
```
