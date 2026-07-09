import logging
from typing import List, Dict, Any
import numpy as np
from sqlalchemy.orm import Session
from app.services.llm_service import LLMService
from app.models.embedding import RoadmapEmbedding
from app.models.roadmap import Roadmap

logger = logging.getLogger(__name__)

def compute_cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """
    Computes cosine similarity between two vector lists with a NumPy implementation
    and a pure Python fallback.
    """
    try:
        a = np.array(v1, dtype=np.float32)
        b = np.array(v2, dtype=np.float32)
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return float(dot_product / (norm_a * norm_b))
    except Exception as e:
        logger.debug(f"NumPy similarity calculation failed, falling back to pure Python: {e}")
        # Pure Python fallback
        dot_product = sum(x * y for x, y in zip(v1, v2))
        norm_a = sum(x * x for x in v1) ** 0.5
        norm_b = sum(x * x for x in v2) ** 0.5
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot_product / (norm_a * norm_b)


class RAGService:
    @staticmethod
    def chunk_roadmap(roadmap: Roadmap) -> List[str]:
        """
        Splits a roadmap object into logical, semantic text chunks for indexing.
        """
        chunks = []
        
        # Chunk 1: Metadata and Overview
        skills_str = ", ".join([s.skill_name for s in roadmap.skills])
        overview_chunk = (
            f"Roadmap Overview:\n"
            f"Goal: {roadmap.goal_title}\n"
            f"Experience Level: {roadmap.experience}\n"
            f"Learning Style: {roadmap.learning_style}\n"
            f"Weekly Available Hours: {roadmap.weekly_hours} hours\n"
            f"Total Estimated Hours: {roadmap.estimated_hours} hours\n"
            f"Skills Covered: {skills_str}"
        )
        chunks.append(overview_chunk)

        # Chunks 2+: Tasks and details
        for index, task in enumerate(roadmap.tasks, start=1):
            subtasks_str = ", ".join([sub.title for sub in task.subtasks])
            resources_str = "\n".join([f"- {res}" for res in getattr(task, 'resources', []) or []])
            
            task_chunk = (
                f"Roadmap Task {index} details:\n"
                f"Task Title: {task.title}\n"
                f"Estimated Time to Complete: {task.estimated_hours} hours\n"
                f"Milestones/Subtasks: {subtasks_str}\n"
                f"Curated Resources:\n{resources_str if resources_str else 'None recommended'}"
            )
            chunks.append(task_chunk)
            
        return chunks

    @classmethod
    def index_roadmap(cls, db: Session, roadmap: Roadmap) -> int:
        """
        Chunks the roadmap, generates embeddings for each chunk, and saves them
        to the database. Fallbacks to empty embeddings if provider is missing.
        """
        logger.info(f"Indexing roadmap {roadmap.id} into vector database...")
        chunks = cls.chunk_roadmap(roadmap)
        
        try:
            # Delete any existing embeddings for this roadmap to prevent duplicates
            db.query(RoadmapEmbedding).filter(RoadmapEmbedding.roadmap_id == roadmap.id).delete()
            
            for chunk in chunks:
                try:
                    embedding = LLMService.get_embedding(chunk)
                except ValueError as ve:
                    logger.debug(f"Dense embedding generation skipped: {ve}. Storing empty embedding for local TF-IDF.")
                    embedding = []
                
                db_embedding = RoadmapEmbedding(
                    roadmap_id=roadmap.id,
                    chunk_content=chunk,
                    embedding=embedding
                )
                db.add(db_embedding)
            
            db.commit()
            logger.info(f"Successfully indexed {len(chunks)} chunks for roadmap {roadmap.id}")
            return len(chunks)
        except Exception as e:
            db.rollback()
            logger.error(f"Failed to index roadmap {roadmap.id}: {e}")
            raise

    @classmethod
    def _tfidf_retrieve(cls, query: str, documents: List[str]) -> List[Dict[str, Any]]:
        """
        Computes document similarity using a classic tf-idf vector space model in pure Python.
        """
        import re
        import math

        def tokenize(text: str) -> List[str]:
            return re.findall(r'\b\w+\b', text.lower())

        doc_tokens = [tokenize(doc) for doc in documents]
        vocab = list(set(t for doc in doc_tokens for t in doc))
        vocab_index = {t: i for i, t in enumerate(vocab)}

        # IDF Calculation
        idf = {}
        num_docs = len(documents)
        for t in vocab:
            doc_count = sum(1 for doc in doc_tokens if t in doc)
            idf[t] = math.log((1 + num_docs) / (1 + doc_count)) + 1

        def get_tfidf_vector(tokens: List[str]) -> List[float]:
            vector = [0.0] * len(vocab)
            if not tokens:
                return vector
            counts = {}
            for t in tokens:
                counts[t] = counts.get(t, 0) + 1
            for t, count in counts.items():
                if t in vocab_index:
                    tf = count / len(tokens)
                    vector[vocab_index[t]] = tf * idf[t]
            return vector

        doc_vectors = [get_tfidf_vector(toks) for toks in doc_tokens]
        query_tokens = tokenize(query)
        query_vector = get_tfidf_vector(query_tokens)

        scored = []
        for idx, doc_vector in enumerate(doc_vectors):
            sim = compute_cosine_similarity(query_vector, doc_vector)
            scored.append({
                "chunk_content": documents[idx],
                "similarity": sim
            })
        return scored

    @classmethod
    def retrieve_context(cls, db: Session, roadmap_id: str, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieves the top_k most relevant roadmap chunks matching the query.
        Falls back to local TF-IDF if dense embeddings are not configured.
        """
        logger.info(f"Retrieving RAG context for query: '{query}' on roadmap {roadmap_id}")
        
        use_dense = True
        query_embedding = []
        
        try:
            query_embedding = LLMService.get_embedding(query)
        except ValueError:
            logger.info("No dense embedding key configured. Falling back to local TF-IDF sparse retrieval.")
            use_dense = False
        except Exception as e:
            logger.warning(f"Error during query embedding: {e}. Falling back to local TF-IDF.")
            use_dense = False

        # Fetch all chunks for this roadmap
        db_embeddings = db.query(RoadmapEmbedding).filter(RoadmapEmbedding.roadmap_id == roadmap_id).all()
        
        if not db_embeddings:
            logger.warning(f"No indexed roadmap chunks found for roadmap {roadmap_id}")
            return []

        # If any stored chunk has empty embeddings, force TF-IDF
        if use_dense and any(not item.embedding for item in db_embeddings):
            logger.info("Found chunks with empty embedding vectors. Forcing local TF-IDF retrieval.")
            use_dense = False

        if use_dense:
            scored_chunks = []
            for item in db_embeddings:
                similarity = compute_cosine_similarity(query_embedding, item.embedding)
                scored_chunks.append({
                    "chunk_content": item.chunk_content,
                    "similarity": similarity
                })
        else:
            scored_chunks = cls._tfidf_retrieve(query, [item.chunk_content for item in db_embeddings])

        scored_chunks.sort(key=lambda x: x["similarity"], reverse=True)
        retrieved = scored_chunks[:top_k]
        
        logger.info(f"Retrieved {len(retrieved)} relevant chunks. Top score: {retrieved[0]['similarity'] if retrieved else 0.0}")
        return retrieved
