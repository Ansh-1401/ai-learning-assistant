from sqlalchemy import Column, String, Integer, DateTime, ForeignKey, JSON, Text
from sqlalchemy.orm import relationship
import datetime
import uuid
from app.core.database import Base

class ProjectRecommendation(Base):
    __tablename__ = "projects"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    roadmap_id = Column(String(36), ForeignKey("roadmaps.id", ondelete="SET NULL"), nullable=True)
    goal_title = Column(String(255), nullable=True)
    title = Column(String(255), nullable=False)
    difficulty = Column(String(50), nullable=False)
    estimated_hours = Column(Integer, nullable=False)
    tech_stack = Column(JSON, nullable=False)  # List of strings
    features = Column(JSON, nullable=False)    # List of strings
    why_this_project = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    # Relationship to roadmap (optional)
    roadmap = relationship("Roadmap")
