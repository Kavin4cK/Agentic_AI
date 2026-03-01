"""
AI Travel Concierge – RAG Engine
Document ingestion, chunking, embedding, and retrieval using ChromaDB.
"""

import os
import uuid
from typing import Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_settings
from monitoring.logger import get_logger

logger = get_logger(__name__)


class RAGEngine:
    """Retrieval-Augmented Generation engine using ChromaDB."""

    def __init__(self):
        settings = get_settings()
        persist_dir = os.path.abspath(settings.chroma_persist_dir)
        os.makedirs(persist_dir, exist_ok=True)

        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="travel_documents",
            metadata={"hnsw:space": "cosine"},
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        logger.info(
            f"RAG Engine initialized. Collection has {self.collection.count()} documents."
        )

    def ingest_text(self, text: str, filename: str, doc_id: Optional[str] = None) -> dict:
        """
        Ingest a text document into the vector store.

        Args:
            text: The document text content.
            filename: Original filename for metadata.
            doc_id: Optional document ID; generated if not provided.

        Returns:
            dict with doc_id and chunk_count.
        """
        if not doc_id:
            doc_id = str(uuid.uuid4())

        # Split into chunks
        chunks = self.text_splitter.split_text(text)

        if not chunks:
            logger.warning(f"No chunks produced from document: {filename}")
            return {"doc_id": doc_id, "chunk_count": 0}

        # Generate IDs and metadata for each chunk
        ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": i,
                "total_chunks": len(chunks),
            }
            for i in range(len(chunks))
        ]

        # Add to ChromaDB (uses default embedding function)
        self.collection.add(
            documents=chunks,
            ids=ids,
            metadatas=metadatas,
        )

        logger.info(f"Ingested '{filename}': {len(chunks)} chunks, doc_id={doc_id}")
        return {"doc_id": doc_id, "chunk_count": len(chunks)}

    def query(self, query_text: str, n_results: int = 3, max_chars: int = 8000) -> str:
        """
        Query the vector store for relevant document chunks.

        Args:
            query_text: The search query.
            n_results: Number of results to return.

        Returns:
            Formatted context string from matching chunks.
        """
        if self.collection.count() == 0:
            return ""

        try:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=min(n_results, self.collection.count()),
            )

            if not results["documents"] or not results["documents"][0]:
                return ""

            context_parts = []
            total_chars = 0
            for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
                source = meta.get("filename", "Unknown")
                chunk_text = f"[Source: {source}]\n{doc}"

                remaining = max_chars - total_chars
                if remaining <= 0:
                    break

                if len(chunk_text) > remaining:
                    chunk_text = chunk_text[:remaining].rstrip() + "\n...[truncated]"

                context_parts.append(chunk_text)
                total_chars += len(chunk_text)

                if total_chars >= max_chars:
                    break

            context = "\n\n---\n\n".join(context_parts)
            logger.info(
                f"RAG query '{query_text[:50]}...' returned {len(context_parts)} chunks"
            )
            return context

        except Exception as e:
            logger.error(f"RAG query failed: {e}")
            return ""

    def delete_document(self, doc_id: str):
        """Remove all chunks for a given document from the vector store."""
        try:
            # Get all chunk IDs for this document
            results = self.collection.get(
                where={"doc_id": doc_id},
            )
            if results["ids"]:
                self.collection.delete(ids=results["ids"])
                logger.info(f"Deleted {len(results['ids'])} chunks for doc_id={doc_id}")
        except Exception as e:
            logger.error(f"Failed to delete document {doc_id}: {e}")

    def get_stats(self) -> dict:
        """Get statistics about the vector store."""
        return {
            "total_chunks": self.collection.count(),
        }


# ─── Singleton ───

_rag_engine: Optional[RAGEngine] = None


def get_rag_engine() -> RAGEngine:
    """Get or create the RAG engine (singleton)."""
    global _rag_engine
    if _rag_engine is None:
        _rag_engine = RAGEngine()
    return _rag_engine
