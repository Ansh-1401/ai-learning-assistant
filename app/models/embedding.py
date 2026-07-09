from sqlalchemy import Column, String, Integer, DateTime, ForeignKey, Text, JSON
from sqlalchemy.orm import relationship
import datetime
from app.core.database import Base

class RoadmapEmbedding(Base):
    __tablename__ = "roadmap_embeddings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    roadmap_id = Column(String(36), ForeignKey("roadmaps.id", ondelete="CASCADE"), nullable=False)
    chunk_content = Column(Text, nullable=False)
    embedding = Column(JSON, nullable=False)  # Stored as a list of floats (JSON array)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    roadmap = relationship("Roadmap")
