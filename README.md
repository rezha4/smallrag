# smallrag

Small implementation of an RAG (retrieval-augmented generation) with bun, hono, sqlite-vec, and langchain (ollama)

## Installing

Make sure you have [ollama](https://ollama.com/download/linux) with `embeddinggemma` & `gemma3` model, and [bun](https://bun.com/) installed on your machine.

Install dependencies:

```sh
bun install
```

## Running the app

Run:

```sh
bun run dev
```

open http://localhost:3000

Ingesting documents:  
POST /ingest with this body:

```json
{
  "documents": "some documents"
}
```

Querying:  
POST /query with this body:

```json
{
  "query": "some query"
}
```
