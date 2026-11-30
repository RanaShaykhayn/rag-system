# RAG System with LLM-as-a-Judge Evaluation

A small Retrieval-Augmented Generation (RAG) project that retrieves relevant parts of a document, generates an answer from them and evaluates retrieval with an LLM judge.

## 🎯 Problem

A language model does not automatically know the content of your own documents. RAG retrieves relevant text and gives it to the model as context.

## 💡 How It Works

```mermaid
flowchart TD
    A[Text documents] --> B[Line-based chunking]
    B --> C[Chunk embeddings]
    D[Question] --> E[Question embedding]
    C --> F[Cosine similarity search]
    E --> F
    F --> G{Any chunk above threshold?}
    G -- No --> H[Not found message]
    G -- Yes --> I[Gemini Flash answers from the context]
```

- **Chunking:** each non-empty line is one chunk.
- **Embeddings:** `gemini-embedding-001`.
- **Retrieval:** top 2 chunks by cosine similarity, keeping scores of at least 0.60. This threshold is an initial value and has not been calibrated.
- **Generation:** `gemini-2.5-flash`, instructed to answer only from the retrieved context.

## 📊 Evaluation

For each question in the golden set, the top retrieved chunk is checked by an LLM judge (`gemini-2.5-flash`): does it contain the information needed for the expected answer?

| Metric | Result |
|---|---|
| Judged hit rate@1 | 5/5 |

The script output labels this metric "Precision".

This evaluates **retrieval only**, not the generated answers.

Separately, a manual check of the generation step used two questions: an in-document question was answered correctly, and an unrelated question returned the "not found" message.

## 🚀 How to Run

1. Install the dependencies:

```bash
pip install -r requirements.txt
```

2. Create a `.env` file (never commit it):

```text
GEMINI_API_KEY=your_api_key_here
```

3. Ask the example questions:

```bash
python -m src.rag
```

4. Run the evaluation (calls the Gemini API):

```bash
python -m test.test_evaluator
```

## 🌐 API (FastAPI)

The project also includes a FastAPI interface for local use.

Start the server:

```bash
uvicorn api:app --reload
```

Open http://127.0.0.1:8000/docs to try the API.

`POST /ask` takes a question of 1 to 500 characters (surrounding spaces are removed) and returns a generated answer:

```json
{"question": "How many days of annual leave do I have?"}
```

Invalid input returns status `422`. If answering fails, the API returns status `502`.

The API has no authentication, so do not expose it publicly.

## ⚠️ Limitations

- The golden set has only 5 questions on a very small document, so the result does not show general performance.
- The golden set has no unanswerable questions.
- The judge is a language model and can make mistakes.
- Line-based chunking may split related information in longer documents.
- Embeddings are kept in memory and rebuilt on every run.