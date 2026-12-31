"""Step 6a. Find the policy sections that fit a complaint."""
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from config import POLICIES

EMBEDDER = "BAAI/bge-small-en-v1.5"      # beat all-MiniLM-L6-v2 on our test questions (see evaluate.py)
TOP_K = 4


def load_sections():
    """Each '## heading' of a policy file becomes one chunk. Its id is 'file#heading'."""
    sections = []
    for file in sorted(POLICIES.glob("*.md")):
        title, *parts = file.read_text(encoding="utf-8").split("\n## ")
        title = title.lstrip("# ").strip()
        for part in parts:
            heading, body = part.split("\n", 1)
            sections.append({"id": f"{file.stem}#{heading.strip()}", "text": f"{title}. {heading.strip()}. {body.strip()}"})
    return sections


@lru_cache(maxsize=1)
def store():
    """Embed all sections once and keep them in Chroma."""
    model = SentenceTransformer(EMBEDDER)
    sections = load_sections()
    col = chromadb.EphemeralClient().get_or_create_collection("policies", configuration={"hnsw": {"space": "cosine"}})
    col.upsert(ids=[s["id"] for s in sections], documents=[s["text"] for s in sections],
               embeddings=model.encode([s["text"] for s in sections], normalize_embeddings=True).tolist())
    return model, col


def by_ids(ids):
    """The text of saved policy ids, used when a case is opened again."""
    return " ".join(s["text"] for s in load_sections() if s["id"] in ids)


def search(query, k=TOP_K):
    model, col = store()
    r = col.query(query_embeddings=model.encode([query], normalize_embeddings=True).tolist(), n_results=k)
    return [{"id": i, "text": t, "score": round(1 - d, 2)}
            for i, t, d in zip(r["ids"][0], r["documents"][0], r["distances"][0])]
