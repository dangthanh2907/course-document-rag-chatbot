import re
from typing import List, Dict


def split_into_sentences(text: str) -> List[str]:
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\[])', text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_documents(
    documents: List[Dict],
    chunk_size: int = 512,
    chunk_overlap: int = 128
) -> List[Dict]:
    chunks = []
    chunk_counter = 0

    for doc in documents:
        doc_id = doc["doc_id"]
        title = doc["title"]
        sentences = split_into_sentences(doc["text"])

        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sent_len = len(sentence)

            if current_length + sent_len > chunk_size and current_chunk:
                chunk_text = " ".join(current_chunk)
                chunks.append({
                    "chunk_id": f"chunk_{chunk_counter}",
                    "doc_id": doc_id,
                    "title": title,
                    "text": chunk_text
                })
                chunk_counter += 1

                overlap_chunk = []
                overlap_len = 0
                for prev_sent in reversed(current_chunk):
                    if overlap_len + len(prev_sent) <= chunk_overlap:
                        overlap_chunk.insert(0, prev_sent)
                        overlap_len += len(prev_sent) + 1
                    else:
                        break
                current_chunk = overlap_chunk
                current_length = overlap_len

            current_chunk.append(sentence)
            current_length += sent_len + 1

        if current_chunk:
            chunks.append({
                "chunk_id": f"chunk_{chunk_counter}",
                "doc_id": doc_id,
                "title": title,
                "text": " ".join(current_chunk)
            })
            chunk_counter += 1

    return chunks
