import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

class HybridMAAARetriever:
    def __init__(self, db_path="./chroma_db"):
        client = chromadb.PersistentClient(path=db_path)
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")
        self.collection = client.get_collection("maaa_policies", embedding_function=embed_fn)
        data = self.collection.get()
        self.docs = data["documents"]
        self.ids = data["ids"]
        self.bm25 = BM25Okapi([d.lower().split() for d in self.docs])
        self.reranker = CrossEncoder("BAAI/bge-reranker-base")

    def search(self, query: str, top_k: int = 2, min_similarity: float = 0.45):
        # 1. Dense Semantic Search
        dense = self.collection.query(query_texts=[query], n_results=len(self.docs))
        dense_ranks = {doc_id: rank for rank, doc_id in enumerate(dense["ids"][0])}

        # 2. Lexical BM25 Search (catches exact codes like Form WFA-9 & P0)
        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_order = sorted(range(len(self.docs)), key=lambda i: bm25_scores[i], reverse=True)
        bm25_ranks = {self.ids[idx]: rank for rank, idx in enumerate(bm25_order)}

        # 3. Reciprocal Rank Fusion (k=60)
        rrf = {}
        for doc_id in self.ids:
            rrf[doc_id] = 1/(60 + dense_ranks[doc_id]) + 1/(60 + bm25_ranks[doc_id])

        candidates = sorted(self.ids, key=lambda x: rrf[x], reverse=True)[:3]
        cand_texts = [self.docs[self.ids.index(cid)] for cid in candidates]

        # 4. Cross-Encoder Rerank + Confidence Gate
        pairs = [[query, txt] for txt in cand_texts]
        rerank_scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidates, cand_texts, rerank_scores), key=lambda x: x[2], reverse=True)

        if not ranked or ranked[0][2] < min_similarity:
            return {"status": "OUT_OF_SCOPE", "chunks": [], "top_score": float(ranked[0][2]) if ranked else 0.0}

        return {
            "status": "POLICY_LOOKUP",
            "top_score": float(ranked[0][2]),
            "chunks": [{"id": r[0], "text": r[1], "score": float(r[2])} for r in ranked[:top_k]]
        }