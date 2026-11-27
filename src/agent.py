import os
from openai import OpenAI
from dotenv import load_dotenv
from agent_tools import HybridMAAARetriever

load_dotenv()

class MAAAPolicyAgent:
    def __init__(self):
        self.retriever = HybridMAAARetriever()
        self.llm = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY", "ollama"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        )
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    def ask(self, query: str, top_k: int = 2, min_similarity: float = 0.45) -> dict:
        retrieval = self.retriever.search(query, top_k=top_k, min_similarity=min_similarity)

        # Confidence Gate: Refuse safely before calling LLM if context is weak
        if retrieval["status"] == "OUT_OF_SCOPE":
            return {
                "answer": "I don't have information about that in the provided MAAA policy documents.",
                "sources": [],
                "confidence": retrieval["top_score"]
            }

        context_block = "\n\n---\n\n".join(
            [f"[{c['id']}]\n{c['text']}" for c in retrieval["chunks"]]
        )

        system_prompt = (
            "You are the internal Policy & Operations Agent for MAAA. "
            "Answer ONLY using the provided context chunks. Cite every fact inline "
            "using [Chunk #N]. If the answer is missing, reply exactly: "
            "'I don't have information about that in the provided MAAA policy documents.'"
        )

        res = self.llm.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {query}"}
            ],
            temperature=0.0
        )
        return {
            "answer": res.choices[0].message.content,
            "sources": retrieval["chunks"],
            "confidence": retrieval["top_score"]
        }