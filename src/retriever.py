import re
import numpy as np
import faiss
from typing import List, Dict
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


def simple_tokenize(text: str) -> List[str]:
    return re.findall(r'\w+', text.lower())


class BM25Retriever:
    def __init__(self, chunks: List[Dict]):
        self.chunks = chunks
        tokenized_corpus = [simple_tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        tokenized_query = simple_tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            item = self.chunks[idx].copy()
            item["score"] = float(scores[idx])
            results.append(item)
        return results


class DenseFaissRetriever:
    def __init__(
        self,
        chunks: List[Dict],
        embed_model_name: str = "BAAI/bge-large-en-v1.5",
        reranker_model_name: str = "BAAI/bge-reranker-large",
        use_reranker: bool = True,
        device: str = "cuda"
    ):
        self.chunks = chunks
        self.use_reranker = use_reranker
        self.embedder = SentenceTransformer(embed_model_name, device=device)
        
        if self.use_reranker and reranker_model_name:
            self.reranker = CrossEncoder(reranker_model_name, device=device)
        else:
            self.reranker = None

        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True
        )
        embeddings = np.array(embeddings, dtype="float32")
        
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        candidate_k = top_k * 4 if self.reranker else top_k
        candidate_k = min(candidate_k, len(self.chunks))

        query_emb = self.embedder.encode(
            [query],
            normalize_embeddings=True
        )
        query_emb = np.array(query_emb, dtype="float32")
        
        scores, indices = self.index.search(query_emb, candidate_k)
        candidates = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                item = self.chunks[idx].copy()
                item["score"] = float(score)
                candidates.append(item)

        if self.reranker and candidates:
            pairs = [[query, c["text"]] for c in candidates]
            rerank_scores = self.reranker.predict(pairs)
            for c, r_score in zip(candidates, rerank_scores):
                c["score"] = float(r_score)
            candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)

        return candidates[:top_k]
