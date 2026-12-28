# Wonderland RAG

[![CI](https://github.com/hzajkani/wonderland-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/hzajkani/wonderland-rag/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

A command-line chatbot that answers questions about *Alice's Adventures in Wonderland*, using only passages retrieved from the book. It is built with [LlamaIndex](https://www.llamaindex.ai/) and includes a [Ragas](https://docs.ragas.io/) evaluation suite for comparing retrieval settings.

Embedding, vector search and reranking run on your machine. The LLMs run on OpenRouter or Groq, so your questions and the retrieved passages, including the path of the source file, are sent to that provider.

**Highlights**

- Two-stage retrieval: fast vector search, then a more precise cross-encoder reranker
- HyDE query rewriting and follow-up questions that use the chat history
- Says "I don't know" when the retrieved text has no answer
- Four-stage evaluation with an LLM judge, which can resume after a rate limit
- Switching between OpenRouter and Groq takes one line

## Example

```text
You: What does the White Rabbit take out of its waistcoat-pocket?

Bot: The White Rabbit takes a **watch** out of its waistcoat-pocket.

You: And what does Alice do when she sees that?

Bot: When Alice sees the White Rabbit pull a watch out of its waistcoat-pocket,
she is startled and instantly springs to her feet. The sight of a rabbit with a
pocket and a watch is something she has never seen before, so her curiosity is
"burning." She immediately runs after the Rabbit, dashing across the field, and
manages to be just in time to watch it disappear down a large rabbit-hole under
the hedge.

You: What is the capital of Germany?

Bot: I don't know.
```

## How it works

```mermaid
flowchart LR
    Q[Question + chat history] --> C[Condense to a<br/>standalone question]
    C --> H[HyDE: draft a<br/>hypothetical answer]
    H --> R[Vector search<br/>top 10 chunks]
    R --> X[Cross-encoder rerank<br/>top 5 chunks]
    X --> L[LLM answers from<br/>the retrieved chunks]
```

1. **Indexing.** On the first run, the files in `data/` are split into 256-token chunks (25 overlap), embedded and saved to `local_storage/vector_store/`. Later runs load the saved index.
2. **Condensing.** Follow-up questions are rewritten so they make sense without the chat history.
3. **HyDE.** A smaller LLM drafts a hypothetical answer, which is used for the search together with the original question.
4. **Two-stage retrieval.** Vector search fetches 10 candidates, and a cross-encoder keeps the best 5.
5. **Answering.** The LLM is told to use only the retrieved context, and to say it doesn't know if the answer isn't there.

Older messages are summarised once the chat history passes 2,000 tokens.

| Role | Model |
| --- | --- |
| Chat LLM | `openai/gpt-oss-120b` |
| Helper LLM (HyDE, chat summaries) | `openai/gpt-oss-20b` |
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Evaluation judge | `openai/gpt-oss-20b` |
| Evaluation embeddings | `BAAI/bge-large-en-v1.5` |

### Design decisions

- **Small chunks (256 tokens).** The embedding model reads at most 512 tokens and counts them differently from the text splitter, so the chunk size stays well below that limit.
- **A smaller helper LLM.** HyDE passages and chat summaries don't need the large model, so a faster one writes them.
- **A separate judge.** The evaluation uses a different model from the chatbot, so the chatbot doesn't grade its own answers.
- **A fixed host.** OpenRouter can route a request to many hosts. Requests are pinned to Groq to keep evaluation scores comparable.
- **Questions without an answer.** The test set includes one question unrelated to the book and one that the book leaves open, to check that the chatbot doesn't invent answers.

## Setup

You need Python 3.11 or newer and an API key for [OpenRouter](https://openrouter.ai/) (the default) or [Groq](https://console.groq.com/).

```bash
git clone https://github.com/hzajkani/wonderland-rag.git
cd wonderland-rag

python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env           # then add your API key
```

Only the key of the provider you use is required. To use Groq, set `LLM_PROVIDER = "groq"` in `src/provider.py`.

## Usage

```bash
python main.py
```

The first run also downloads the embedding and reranker models. Type `exit` or `quit` to stop.

### Use your own documents

Replace the files in `data/`, delete the saved index and start the chatbot again:

```bash
rm -rf local_storage/vector_store
```

## Configuration

The chatbot settings are in `src/config.py`:

| Setting | Default | Purpose |
| --- | --- | --- |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 256 / 25 | Chunking, in tokens |
| `SIMILARITY_TOP_K` | 10 | Chunks fetched by vector search |
| `RERANKER_TOP_N` | 5 | Chunks kept after reranking |
| `USE_HYDE` | `True` | Turns HyDE on or off |
| `CHAT_MEMORY_TOKEN_LIMIT` | 2000 | History size before summarising |

The saved index is not rebuilt automatically. **Delete `local_storage/vector_store` after changing the chunking, the embedding model or the documents.**

## Evaluation

The evaluation has four stages, each meant to build on the best settings from the one before:

| Command | Compares |
| --- | --- |
| `python evaluate.py baseline` | Nothing: scores the current chunking with plain top-2 retrieval |
| `python evaluate.py chunking` | Chunk size/overlap of 256/25, 384/40 and 512/50 |
| `python evaluate.py reranker` | Fetch 10 keep 2, fetch 10 keep 5, fetch 20 keep 5 |
| `python evaluate.py hyde` | The reranked pipeline with and without HyDE |

Winning settings are not carried over for you. After the chunking stage, update `src/config.py`. After the reranker stage, update `BEST_RERANKER_STRATEGY` in `evaluation/evaluation_config.py`, and the matching values in `src/config.py` for the chatbot.

Each answer gets four scores from 0 to 1:

- **Faithfulness:** is the answer supported by the retrieved chunks?
- **Answer correctness:** does it match the reference answer?
- **Context precision:** are the relevant chunks ranked first?
- **Context recall:** do the chunks contain what the reference answer needs?

Results are written to `evaluation/evaluation_results/` (not tracked by Git) as a detailed CSV and a summary CSV. To print the latest summary of a stage:

```bash
python evaluation/analyse_results.py query_rewrite_evaluation
```

The other prefixes are `baseline_evaluation`, `chunking_evaluation` and `reranker_evaluation`.

If a run hits a rate or credit limit, run the same command again and it continues where it stopped. With Groq, the evaluation pauses for 60 seconds between questions to stay within the free plan's limits.

### Results: HyDE

One run on 28 December 2026 with 256/25 chunks, fetching 10 and keeping 5:

| | Faithfulness | Answer correctness | Context precision | Context recall |
| --- | --- | --- | --- | --- |
| Without HyDE | 0.667 | 0.569 | 0.533 | 0.667 |
| With HyDE | 0.711* | 0.621 | 0.533 | 0.750 |

\* One question could not be scored for faithfulness with HyDE and is left out of that average. On the five questions scored in both runs, faithfulness is 0.800 without HyDE and 0.711 with it.

Treat these numbers as indicative only: they come from a single run over six questions. Two of those have no answer in the book, and the correct reply, "I don't know", scores close to 0 on most metrics, which pulls the averages down.

## Limitations

- **Results depend on the project folder.** LlamaIndex adds the file's absolute path to every chunk, which affects chunking and search. The same settings can therefore give different chunks and scores in another folder.
- **The test set is small.** Six questions are enough to spot large problems, but not to rank similar settings.
- **The index is not updated automatically.** It has to be deleted by hand after a settings change.

## Development

```bash
pip install -r requirements-dev.txt

pytest                  # unit tests, no API key or model download needed
ruff check .            # lint
ruff format --check .   # formatting
```

GitHub Actions runs the same checks on every pull request and every push to `main`.

## Project structure

```text
main.py                  Starts the chatbot
evaluate.py              Runs an evaluation stage
data/                    Source documents
src/
  config.py              Chatbot settings
  provider.py            API provider selection
  model_loader.py        LLM and embedding model setup
  engine.py              Indexing, retrieval and chat loop
evaluation/
  evaluation_config.py   Judge, metrics and experiment settings
  evaluation_questions.py  Test questions and reference answers
  evaluation_engine.py   The four evaluation stages
  analyse_results.py     Prints the latest summary
tests/                   Unit tests
.github/workflows/       CI: lint, formatting and tests
```

## Data

The book text is from [Project Gutenberg](https://www.gutenberg.org/). Its licence terms are included in `data/alice_in_wonderland.txt`.
