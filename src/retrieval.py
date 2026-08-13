import os
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

DEFAULT_COLLECTION_NAME = "document_rag_collection"
DEFAULT_DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma_db")


class VectorStoreManager:
    """
    Manages persistent ChromaDB vector collection and semantic indexing/retrieval using local embeddings.
    """

    def __init__(
        self,
        db_dir: str = DEFAULT_DB_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        **kwargs
    ):
        self.db_dir = db_dir
        self.collection_name = collection_name
        os.makedirs(self.db_dir, exist_ok=True)

        self.chroma_client = chromadb.PersistentClient(path=self.db_dir)

        # Set local embedding function
        self.local_ef = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.chroma_client.get_or_create_collection(
            name=f"{self.collection_name}_local",
            embedding_function=self.local_ef,
            metadata={"hnsw:space": "cosine"}
        )

    def is_document_ingested(self, source_name: str) -> bool:
        """Checks if chunks for a given document source already exist in ChromaDB."""
        existing = self.collection.get(where={"source": source_name}, limit=1)
        return len(existing["ids"]) > 0

    def get_document_chunk_count(self, source_name: str) -> int:
        """Returns total number of chunks stored for a document source."""
        existing = self.collection.get(where={"source": source_name})
        return len(existing["ids"])

    def ingest_chunks(
        self,
        chunks: List[Dict[str, Any]],
        force_reindex: bool = False
    ) -> int:
        """
        Stores chunks in ChromaDB. Generates local embeddings automatically.
        """
        if not chunks:
            return 0

        source_name = chunks[0]["metadata"]["source"]

        # Avoid re-embedding if already present
        if self.is_document_ingested(source_name) and not force_reindex:
            return self.get_document_chunk_count(source_name)

        if force_reindex and self.is_document_ingested(source_name):
            existing = self.collection.get(where={"source": source_name})
            if existing["ids"]:
                self.collection.delete(ids=existing["ids"])

        texts = [chunk["text"] for chunk in chunks]
        ids = [chunk["chunk_id"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        # Local embeddings are calculated automatically by ChromaDB embedding_function
        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas
        )

        return len(chunks)

    def search_similar_chunks(
        self,
        query: str,
        top_k: int = 4,
        source_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Searches ChromaDB vector store for chunks semantically relevant to user query.
        """
        if not query or not query.strip():
            return []

        where_clause = {"source": source_filter} if source_filter else None

        results = self.collection.query(
            query_texts=[query.strip()],
            n_results=top_k,
            where=where_clause
        )

        retrieved_chunks = []
        if results and results["documents"] and results["documents"][0]:
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            distances = results["distances"][0] if "distances" in results and results["distances"] else [0.0] * len(docs)

            for text, meta, dist in zip(docs, metas, distances):
                retrieved_chunks.append({
                    "text": text,
                    "metadata": meta,
                    "distance": dist
                })

        return retrieved_chunks
