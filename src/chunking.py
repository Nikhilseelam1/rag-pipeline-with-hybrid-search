import re

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

# matches markdown headers so structure-aware chunking can split on them first
HEADER_PATTERN = re.compile(r"\n(?=#{1,3}\s)")
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")


def chunk_fixed(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Baseline: fixed-size chunks with overlap, no awareness of structure."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_text(text)


def chunk_structure_aware(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split on section headers first, then recursively fill each section
    to chunk_size so we never cut a section header off from its content."""
    sections = HEADER_PATTERN.split(text)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)

    chunks = []
    for section in sections:
        section = section.strip()
        if section:
            chunks.extend(splitter.split_text(section))
    return chunks


def chunk_semantic(text: str, embed_fn, threshold: float = 0.75, max_chunk_size: int = 1500) -> list[str]:
    """Group sentences together as long as they stay semantically similar
    to the sentence before them, breaking the chunk when topic shifts."""
    sentences = [s.strip() for s in SENTENCE_PATTERN.split(text) if s.strip()]
    if not sentences:
        return []
    if len(sentences) == 1:
        return sentences

    embeddings = embed_fn(sentences)

    chunks = []
    current = [sentences[0]]
    current_len = len(sentences[0])

    for i in range(1, len(sentences)):
        sim = _cosine_sim(embeddings[i - 1], embeddings[i])
        if sim < threshold or current_len >= max_chunk_size:
            chunks.append(" ".join(current))
            current = [sentences[i]]
            current_len = len(sentences[i])
        else:
            current.append(sentences[i])
            current_len += len(sentences[i])

    if current:
        chunks.append(" ".join(current))

    return chunks


def _cosine_sim(a, b) -> float:
    a, b = np.array(a), np.array(b)
    return float(a.dot(b) / (np.linalg.norm(a) * np.linalg.norm(b)))
