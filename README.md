# AI Study Assistant

A small FastAPI service that streams answers, writes validated quizzes and answers
questions from your notes. It runs on Mistral or OpenAI, chosen by one setting.

## Setup

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and add your API key. `.env` is in `.gitignore`: never commit it.

## Run

```bash
uvicorn main:app
```

Interactive docs: http://127.0.0.1:8000/docs

## Endpoints

| Endpoint | What it does |
| --- | --- |
| `GET /health` | Shows the active provider |
| `GET /chat?question=...` | Streams the answer as plain text |
| `POST /quiz` | Returns a quiz checked by Pydantic |
| `POST /notes` | Adds notes for RAG (kept in memory, lost on restart) |
| `POST /ask` | Answers from the notes and returns the sources used |

```bash
# -N turns off curl's buffering, so you see the text arrive
curl -N -G http://127.0.0.1:8000/chat --data-urlencode "question=Give me 3 study tips"

curl http://127.0.0.1:8000/quiz -H "Content-Type: application/json" \
  -d '{"topic": "the water cycle", "num_questions": 2}'

curl http://127.0.0.1:8000/notes -H "Content-Type: application/json" \
  -d '{"text": "The mitochondria is the powerhouse of the cell."}'

curl http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What powers a cell?"}'
```

## Switch provider

1. In `.env`, set `LLM_PROVIDER=openai` (or `mistral`) and check that provider's key is set.
2. Restart the server.
3. Check with `curl http://127.0.0.1:8000/health`.

No code changes: only `llm.py` knows the providers. Add your notes again after a switch,
because embeddings from two providers cannot be compared.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `mistral` | `mistral` or `openai` |
| `MISTRAL_API_KEY` | none | Required when using Mistral |
| `OPENAI_API_KEY` | none | Required when using OpenAI |
| `MISTRAL_MODEL` | `mistral-small-latest` | Chat model |
| `MISTRAL_EMBED_MODEL` | `mistral-embed-2312` | Embedding model |
| `OPENAI_MODEL` | `gpt-6-luna` | Chat model |
| `OPENAI_EMBED_MODEL` | `text-embedding-3-small` | Embedding model |
| `LLM_MAX_RETRIES` | `4` | Retries after a 429 error |
| `LLM_RETRY_BASE_DELAY` | `1.0` | First wait in seconds, doubled each time |
| `MISTRAL_BASE_URL`, `OPENAI_BASE_URL` | official APIs | Used by the tests |

Model names and free-plan limits change: check the providers' documentation.

## Errors

- **429 from the provider**: the app waits (`Retry-After` if given, otherwise 1s, 2s, 4s...
  plus a little randomness) and retries. If it still fails, the client gets a 429.
- **Invalid quiz**: JSON mode guarantees valid JSON, not the right keys. The app asks once
  more, then returns 502. It never returns an invalid quiz.
- **Missing key or unknown provider**: 503 with a message saying what to fix.

## Tests

```bash
python -m pytest
```

They run on both providers with the real SDKs against a fake local provider, so they need
no key and cost nothing.

## Evidence

With the server running and a real key, in a second terminal:

```bash
python collect_evidence.py
```

This saves the arrival time of each `/chat` piece and a schema-checked quiz in
`evidence/<provider>.txt`. Switch provider, restart, and run it again for the second one.
