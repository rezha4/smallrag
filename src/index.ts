import { Hono } from "hono";
import { Database } from "bun:sqlite";
import { OllamaEmbeddings } from "@langchain/ollama";
import * as sqliteVec from "sqlite-vec";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

// database setup
const db = new Database("db");

sqliteVec.load(db);

db.run(`
  CREATE VIRTUAL TABLE IF NOT EXISTS documents USING vec0(
    content TEXT NOT NULL,
    embedding FLOAT[768]
  )
`);

// embedding setup
const embeddings = new OllamaEmbeddings({
  model: "embeddinggemma",
  baseUrl: "http://localhost:11434",
});

// text splitter setup
const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 500,
  chunkOverlap: 20,
});

const app = new Hono();

app.get("/", (c) => c.text("small rag is running"));

app.post("/ingest", async (c) => {
  try {
    const { documents } = await c.req.json();

    if (!documents) {
      return c.json({ error: "Documents array is required" }, 400);
    }

    const chunks = await splitter.splitText(documents);

    const query = db.query(
      "INSERT INTO documents (content, embedding) VALUES (?, ?)"
    );

    for (const chunk of chunks) {
      const embedding = await embeddings.embedQuery(chunk);

      query.run(chunk, new Float32Array(embedding));
    }

    return c.json({ message: "Documents ingested" });
  } catch (error) {
    return c.json({ error: error }, 500);
  }
});

app.post("/query", async (c) => {
  const { query } = await c.req.json();

  if (!query) {
    return c.json({ error: "Question is required" }, 400);
  }

  try {
    // perform similarity search
    const embedding = await embeddings.embedQuery(query);
    const rawResults = db
      .query(
        `
      SELECT
        rowid as id,
        content,
        distance
      FROM documents
      WHERE embedding MATCH ?
      LIMIT ?
    `
      )
      .all(new Float32Array(embedding), 3);

    const relevantDocs = rawResults.map((result: any) => ({
      id: result.id,
      content: result.content,
      score: 1 - result.distance,
    }));

    const context = relevantDocs
      .map((doc, index) => `[${index + 1}] ${doc.content}`)
      .join("\n\n");

    // llm answer with context + system prompt
    const prompt = `
    You are an assistant that provides accurate and helpful answers by using ONLY the information contained in the provided documents.
    Do not use any external knowledge or guess answers. If you do not know or context does not match, say so.

    Context:
    ${context}

    Question: ${query}

    Answer:`;

    const response = await fetch(
      "http://localhost:11434/api/generate",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: "gemma3",
          prompt: prompt,
          stream: false, // get full response at once
        }),
      }
    );

    if (!response.ok) {
      throw new Error(
        `Ollama API returned an error: ${response.statusText}`
      );
    }

    const data: any = await response.json();

    return c.json({
      answer: data.response.trim(),
      sources: relevantDocs,
    });
  } catch (error) {
    return c.json({ error: error }, 500);
  }
});

export default app;
