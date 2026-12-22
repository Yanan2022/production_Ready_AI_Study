"""A tiny in-memory RAG store. Notes are shared by all users and lost on restart."""

import math

from llm import embed_texts

_store: list[tuple[str, list[float]]] = []  # (chunk text, embedding)


def split_into_chunks(text: str, max_words: int = 120, overlap: int = 20) -> list[str]:
    """Split on blank lines; cut long paragraphs into overlapping windows."""
    chunks = []
    for paragraph in text.split("\n\n"):
        words = paragraph.split()
        start = 0
        while start < len(words):
            chunks.append(" ".join(words[start : start + max_words]))
            if start + max_words >= len(words):
                break
            start += max_words - overlap
    return chunks


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.hypot(*a) * math.hypot(*b)
    return dot / norms if norms else 0.0


async def add_notes(text: str) -> int:
    chunks = split_into_chunks(text)
    if chunks:
        _store.extend(zip(chunks, await embed_texts(chunks), strict=True))
    return len(chunks)


def count() -> int:
    return len(_store)


async def search(question: str, k: int = 3) -> list[str]:
    """Return the k chunks whose meaning is closest to the question."""
    [vector] = await embed_texts([question])
    ranked = sorted(_store, key=lambda item: cosine_similarity(vector, item[1]), reverse=True)
    return [chunk for chunk, _ in ranked[:k]]
