"""
Qdrant Knowledge Base Service.
Handles document chunking, embedding, semantic search, and context retrieval.
"""
import asyncio
import hashlib
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from openai import AsyncOpenAI

from app.config import config


@dataclass
class Document:
    """Document to be stored in knowledge base."""
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doc_id: Optional[str] = None


@dataclass
class Chunk:
    """Chunked document for vector storage."""
    text: str
    embedding: List[float]
    metadata: Dict[str, Any]
    chunk_id: str
    doc_id: str


@dataclass
class SearchResult:
    """Result from semantic search."""
    text: str
    score: float
    metadata: Dict[str, Any]


class QdrantKnowledgeBase:
    """
    Qdrant-based knowledge base with semantic search.
    Supports document chunking, embedding, and context retrieval.
    """
    
    CHUNK_SIZE = 500  # Characters per chunk
    CHUNK_OVERLAP = 50  # Overlap between chunks
    EMBEDDING_MODEL = "text-embedding-3-small"
    
    def __init__(self):
        self.client: Optional[QdrantClient] = None
        self.openai_client = AsyncOpenAI(api_key=config.openai.api_key)
        self._session_context: Dict[str, List[str]] = {}  # call_sid -> retrieved contexts
        
    async def initialize(self) -> bool:
        """Initialize connection to Qdrant."""
        try:
            self.client = QdrantClient(
                host=config.qdrant.host,
                port=config.qdrant.port,
            )
            
            await self._ensure_collection()
            print(f"[Knowledge] Connected to Qdrant at {config.qdrant.host}:{config.qdrant.port}")
            return True
        except Exception as e:
            print(f"[Knowledge] Failed to connect to Qdrant: {e}")
            return False
    
    async def _ensure_collection(self) -> None:
        """Create collection if it doesn't exist."""
        collections = self.client.get_collections()
        collection_names = [c.name for c in collections.collections]
        
        if config.qdrant.collection_name not in collection_names:
            self.client.create_collection(
                collection_name=config.qdrant.collection_name,
                vectors_config=VectorParams(
                    size=config.qdrant.vector_size,
                    distance=Distance.COSINE,
                ),
            )
            print(f"[Knowledge] Created collection: {config.qdrant.collection_name}")
    
    async def add_document(self, document: Document) -> str:
        """
        Add a document to the knowledge base.
        Chunks the document and stores embeddings.
        """
        if not self.client:
            await self.initialize()
        
        doc_id = document.doc_id or str(uuid.uuid4())
        
        chunks = self._chunk_text(document.content)
        
        embeddings = await self._get_embeddings([chunk for chunk in chunks])
        
        points = []
        for i, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_id = f"{doc_id}_{i}"
            
            point = PointStruct(
                id=self._generate_point_id(chunk_id),
                vector=embedding,
                payload={
                    "text": chunk_text,
                    "doc_id": doc_id,
                    "chunk_index": i,
                    **document.metadata,
                },
            )
            points.append(point)
        
        self.client.upsert(
            collection_name=config.qdrant.collection_name,
            points=points,
        )
        
        print(f"[Knowledge] Added document {doc_id} with {len(chunks)} chunks")
        return doc_id
    
    async def search(
        self,
        query: str,
        limit: int = 3,
        score_threshold: float = 0.7,
    ) -> List[SearchResult]:
        """
        Perform semantic search on the knowledge base.
        
        Args:
            query: Search query text
            limit: Maximum number of results
            score_threshold: Minimum similarity score
        
        Returns:
            List of search results with text and scores
        """
        if not self.client:
            await self.initialize()
        
        query_embedding = await self._get_embedding(query)
        
        results = self.client.search(
            collection_name=config.qdrant.collection_name,
            query_vector=query_embedding,
            limit=limit,
            score_threshold=score_threshold,
        )
        
        search_results = []
        for hit in results:
            search_results.append(
                SearchResult(
                    text=hit.payload.get("text", ""),
                    score=hit.score,
                    metadata={k: v for k, v in hit.payload.items() if k != "text"},
                )
            )
        
        return search_results
    
    async def get_context(
        self,
        query: str,
        call_sid: Optional[str] = None,
        limit: int = 3,
    ) -> str:
        """
        Get formatted context for LLM from knowledge base.
        Maintains session context for multi-turn conversations.
        """
        results = await self.search(query, limit=limit)
        
        if not results:
            return ""
        
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(f"[{i}] {result.text}")
        
        context = "\n\n".join(context_parts)
        
        if call_sid:
            if call_sid not in self._session_context:
                self._session_context[call_sid] = []
            self._session_context[call_sid].append(query)
        
        return context
    
    async def get_session_context(self, call_sid: str) -> List[str]:
        """Get all queries made during a call session."""
        return self._session_context.get(call_sid, [])
    
    def clear_session(self, call_sid: str) -> None:
        """Clear session context for a call."""
        if call_sid in self._session_context:
            del self._session_context[call_sid]
    
    def _chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.
        Uses character-based chunking with sentence awareness.
        """
        if len(text) <= self.CHUNK_SIZE:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.CHUNK_SIZE
            
            if end < len(text):
                break_point = end
                for sep in [". ", "! ", "? ", "\n", ", ", " "]:
                    last_sep = text.rfind(sep, start, end)
                    if last_sep > start + self.CHUNK_SIZE // 2:
                        break_point = last_sep + len(sep)
                        break
                end = break_point
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - self.CHUNK_OVERLAP
            if start < 0:
                start = 0
        
        return chunks
    
    async def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for a single text."""
        embeddings = await self._get_embeddings([text])
        return embeddings[0]
    
    async def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts."""
        try:
            response = await self.openai_client.embeddings.create(
                model=self.EMBEDDING_MODEL,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"[Knowledge] Embedding error: {e}")
            return [[0.0] * config.qdrant.vector_size for _ in texts]
    
    def _generate_point_id(self, chunk_id: str) -> int:
        """Generate numeric ID from string chunk_id."""
        hash_bytes = hashlib.md5(chunk_id.encode()).digest()
        return int.from_bytes(hash_bytes[:8], byteorder="big") & 0x7FFFFFFFFFFFFFFF
    
    async def delete_document(self, doc_id: str) -> bool:
        """Delete all chunks for a document."""
        if not self.client:
            return False
        
        try:
            self.client.delete(
                collection_name=config.qdrant.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="doc_id",
                                match=models.MatchValue(value=doc_id),
                            )
                        ]
                    )
                ),
            )
            return True
        except Exception as e:
            print(f"[Knowledge] Delete error: {e}")
            return False
    
    async def list_documents(self) -> List[str]:
        """List all document IDs in the collection."""
        if not self.client:
            return []
        
        try:
            results = self.client.scroll(
                collection_name=config.qdrant.collection_name,
                limit=1000,
                with_payload=["doc_id"],
            )
            
            doc_ids = set()
            for point in results[0]:
                doc_id = point.payload.get("doc_id")
                if doc_id:
                    doc_ids.add(doc_id)
            
            return list(doc_ids)
        except Exception as e:
            print(f"[Knowledge] List error: {e}")
            return []


knowledge_base = QdrantKnowledgeBase()
