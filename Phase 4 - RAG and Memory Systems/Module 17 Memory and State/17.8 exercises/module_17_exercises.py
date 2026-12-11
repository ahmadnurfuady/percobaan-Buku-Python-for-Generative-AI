# 17.8 Module 17 Exercises
import json
import math
import os
import sqlite3
import tempfile
import time
import uuid
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

if os.environ.get("SUMOPOD_API_KEY"):
    _api_key = os.environ["SUMOPOD_API_KEY"]
    _base_url = os.environ.get("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
    LLM_MODEL = os.environ.get("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
    EMBED_MODEL = os.environ.get("SUMOPOD_EMBED_MODEL", "text-embedding-3-large")
elif os.environ.get("OPENROUTER_API_KEY"):
    _api_key = os.environ["OPENROUTER_API_KEY"]
    _base_url = "https://openrouter.ai/api/v1"
    LLM_MODEL = "openai/gpt-4o-mini"
    EMBED_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2:free"
else:
    _api_key = os.environ.get("OPENAI_API_KEY")
    _base_url = None
    LLM_MODEL = "gpt-4o-mini"
    EMBED_MODEL = "text-embedding-3-small"

client = OpenAI(api_key=_api_key, base_url=_base_url)


def embed_texts(texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ----------------------------------------------------------------------
# Exercise 1: HybridMemory (Window + VectorMemory, Deduplicated)
# ----------------------------------------------------------------------
class HybridMemory:
    def __init__(self, session_id: str, window_size: int = 4):
        self.window_size = window_size
        self._turns: list[dict] = []
        self._chroma = chromadb.Client()
        self._col = self._chroma.get_or_create_collection(f"hybrid_{session_id}", metadata={"hnsw:space": "cosine"})

    def add_turn(self, role: str, content: str) -> None:
        turn_id = str(uuid.uuid4())
        turn = {"id": turn_id, "role": role, "content": content}
        self._turns.append(turn)
        emb = embed_texts([content])[0]
        self._col.add(ids=[turn_id], documents=[content], embeddings=[emb], metadatas=[{"role": role}])

    def get_context(self, query: str, top_k_semantic: int = 3) -> list[dict]:
        recent = self._turns[-self.window_size :]
        recent_ids = {t["id"] for t in recent}

        recalled = []
        if self._col.count() > 0:
            q_emb = embed_texts([query])[0]
            res = self._col.query(
                query_embeddings=[q_emb],
                n_results=min(top_k_semantic + len(recent), self._col.count()),
                include=["documents", "metadatas"],
            )
            for tid, doc, meta in zip(res["ids"][0], res["documents"][0], res["metadatas"][0]):
                if tid not in recent_ids:
                    recalled.append({"id": tid, "role": meta["role"], "content": doc})
                if len(recalled) >= top_k_semantic:
                    break
        return recalled + recent


# ----------------------------------------------------------------------
# Exercise 2: Automatic Entity Extraction in Conversation Loop
# ----------------------------------------------------------------------
class AutoEntityChat:
    def __init__(self):
        self.entities: dict[str, dict] = {}
        self.history: list[dict] = []

    def _extract_entities(self, exchange_text: str) -> None:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": 'Extract entities. Return JSON: {"entities": [{"name": str, "facts": str}]}'},
                {"role": "user", "content": exchange_text},
            ],
        )
        for ent in json.loads(resp.choices[0].message.content).get("entities", []):
            name = ent.get("name", "").strip()
            if name:
                self.entities[name] = ent.get("facts", "")

    def chat(self, user_msg: str) -> str:
        entity_ctx = "\n".join(f"- {k}: {v}" for k, v in self.entities.items())
        system_msg = "You are a helpful assistant."
        if entity_ctx:
            system_msg += f"\nKnown entities:\n{entity_ctx}"

        self.history.append({"role": "user", "content": user_msg})
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=150,
            messages=[{"role": "system", "content": system_msg}, *self.history],
        )
        reply = resp.choices[0].message.content.strip()
        self.history.append({"role": "assistant", "content": reply})
        self._extract_entities(f"USER: {user_msg}\nASSISTANT: {reply}")
        return reply


# ----------------------------------------------------------------------
# Exercise 3 & 4: PersistentSession with search_history + MemoryManager
# ----------------------------------------------------------------------
class PersistentSession:
    def __init__(self, session_id: str, db_path: str):
        self.session_id = session_id
        self.db_path = db_path
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, embedding TEXT, ts REAL)"
            )

    def add(self, role: str, content: str) -> None:
        emb = embed_texts([content])[0]
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, embedding, ts) VALUES (?, ?, ?, ?, ?)",
                (self.session_id, role, content, json.dumps(emb), time.time()),
            )

    def get_all(self) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, role, content, ts FROM messages WHERE session_id = ? ORDER BY id",
                (self.session_id,),
            ).fetchall()
        return [{"id": r[0], "role": r[1], "content": r[2], "ts": r[3]} for r in rows]

    def search_history(self, query: str, top_k: int = 3) -> list[dict]:
        q_emb = embed_texts([query])[0]
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT role, content, embedding FROM messages WHERE session_id = ?",
                (self.session_id,),
            ).fetchall()
        scored = [
            {"role": r[0], "content": r[1], "score": round(cosine_similarity(q_emb, json.loads(r[2])), 4)}
            for r in rows
        ]
        return sorted(scored, key=lambda x: x["score"], reverse=True)[:top_k]


class MemoryManager:
    def __init__(self, db_path: str, max_history: int = 50):
        self.db_path = db_path
        self.max_history = max_history

    def get_session(self, user_id: str) -> PersistentSession:
        return PersistentSession(user_id, self.db_path)

    def add_message(self, user_id: str, role: str, content: str) -> None:
        session = self.get_session(user_id)
        session.add(role, content)
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id FROM messages WHERE session_id = ? ORDER BY id DESC",
                (user_id,),
            ).fetchall()
            if len(rows) > self.max_history:
                to_delete = [(r[0],) for r in rows[self.max_history :]]
                conn.executemany("DELETE FROM messages WHERE id = ?", to_delete)

    def export_session(self, user_id: str) -> str:
        return json.dumps(self.get_session(user_id).get_all(), indent=2)


if __name__ == "__main__":
    print("=== Exercise 1: HybridMemory ===")
    hm = HybridMemory("demo_hm", window_size=2)
    hm.add_turn("user", "My favorite database is ChromaDB.")
    hm.add_turn("assistant", "ChromaDB is great for local vector search.")
    hm.add_turn("user", "What is the weather today?")
    hm.add_turn("assistant", "I don't have live weather data.")
    print("Context turns:", [t["content"] for t in hm.get_context("Which database do I like?", top_k_semantic=1)])

    print("\n=== Exercise 2: AutoEntityChat ===")
    bot = AutoEntityChat()
    print("Bot:", bot.chat("Hi, I'm Budi from Surabaya building a RAG app."))
    print("Extracted entities:", bot.entities)

    print("\n=== Exercise 3 & 4: PersistentSession & MemoryManager ===")
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_file = tmp.name
    mgr = MemoryManager(db_file, max_history=3)
    mgr.add_message("user_1", "user", "Remember that I use Python 3.12.")
    mgr.add_message("user_1", "user", "My project uses FastAPI.")
    mgr.add_message("user_1", "user", "Let's deploy to Docker.")
    mgr.add_message("user_1", "user", "And monitor with Prometheus.")
    print("Search 'backend framework':", mgr.get_session("user_1").search_history("backend framework", top_k=1))
    print("Exported (max_history=3):", len(json.loads(mgr.export_session("user_1"))), "messages")
    try:
        Path(db_file).unlink(missing_ok=True)
    except PermissionError:
        pass
