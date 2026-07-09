from sqlalchemy import Column, String, Integer, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
import datetime
import uuid
from app.core.database import Base

class Roadmap(Base):
    __tablename__ = "roadmaps"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    goal_title = Column(String(255), nullable=False)
    experience = Column(String(100), nullable=False)
    learning_style = Column(String(100), nullable=False)
    weekly_hours = Column(Integer, nullable=False)
    estimated_hours = Column(Integer, nullable=False)
    raw_json = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    # Relationships
    skills = relationship("RoadmapSkill", back_populates="roadmap", cascade="all, delete-orphan")
    tasks = relationship("RoadmapTask", back_populates="roadmap", cascade="all, delete-orphan", order_by="RoadmapTask.order_index")

class RoadmapSkill(Base):
    __tablename__ = "roadmap_skills"

    id = Column(Integer, primary_key=True, autoincrement=True)
    roadmap_id = Column(String(36), ForeignKey("roadmaps.id", ondelete="CASCADE"), nullable=False)
    skill_name = Column(String(100), nullable=False)

    roadmap = relationship("Roadmap", back_populates="skills")

class RoadmapTask(Base):
    __tablename__ = "roadmap_tasks"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    roadmap_id = Column(String(36), ForeignKey("roadmaps.id", ondelete="CASCADE"), nullable=False)
    title = Column(String(255), nullable=False)
    estimated_hours = Column(Integer, nullable=False)
    order_index = Column(Integer, nullable=False)

    roadmap = relationship("Roadmap", back_populates="tasks")
    subtasks = relationship("RoadmapSubtask", back_populates="task", cascade="all, delete-orphan", order_by="RoadmapSubtask.order_index")

class RoadmapSubtask(Base):
    __tablename__ = "roadmap_subtasks"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    task_id = Column(String(36), ForeignKey("roadmap_tasks.id", ondelete="CASCADE"), nullable=False)
    title = Column(String(255), nullable=False)
    order_index = Column(Integer, nullable=False)

    task = relationship("RoadmapTask", back_populates="subtasks")
