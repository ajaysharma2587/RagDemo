import chromadb
from chromadb.utils import embedding_functions

def build_vector_store(file_path="data/company_policies.md", db_path="./chroma_db"):
    with open(file_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # Split on Markdown H2 headers to preserve complete policy boundaries
    sections = raw_text.split("\n## ")
    chunks = [
        ("## " + sec.strip() if idx > 0 else sec.strip())
        for idx, sec in enumerate(sections)
        if sec.strip() and not sec.startswith("# MAAA Employee")
    ]

    client = chromadb.PersistentClient(path=db_path)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    try:
        client.delete_collection("maaa_policies")
    except Exception:
        pass

    collection = client.create_collection(
        name="maaa_policies",
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        documents=chunks,
        ids=[f"Chunk #{i+1}" for i in range(len(chunks))],
        metadatas=[{"source": file_path, "chunk_num": i+1} for i in range(len(chunks))]
    )
    print(f"Indexed {len(chunks)} semantic chunks into maaa_policies.")

if __name__ == "__main__":
    build_vector_store()