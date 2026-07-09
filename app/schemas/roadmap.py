from pydantic import BaseModel, Field
from typing import List, Optional

class RoadmapCreate(BaseModel):
    goal_title: str = Field(..., description="The career goal or role title, e.g., 'Backend Developer'", examples=["Backend Developer"])
    experience: str = Field(..., description="Current experience level, e.g., 'Less than 1 year'", examples=["Less than 1 year"])
    known_skills: List[str] = Field(default=[], description="Skills already known by the user", examples=[["Python", "SQL"]])
    learning_style: str = Field(..., description="Learning style preference, e.g., 'Project Based', 'Theory Based'", examples=["Project Based"])
    weekly_hours: int = Field(..., gt=0, description="Hours available for study per week", examples=[15])

class SubtaskSchema(BaseModel):
    title: str = Field(..., description="Title of the subtask")

class TaskSchema(BaseModel):
    title: str = Field(..., description="Title of the task")
    estimated_hours: int = Field(..., gt=0, description="Estimated hours to complete the task")
    subtasks: List[SubtaskSchema] = Field(default=[], description="Subtasks required for this learning milestone")
    resources: List[str] = Field(default=[], description="Curated learning resource links (e.g., docs, tutorials)")

class RoadmapResponse(BaseModel):
    roadmap_id: str = Field(..., description="UUID representing the generated learning roadmap")
    estimated_hours: int = Field(..., description="Total estimated hours to complete the roadmap")
    skills: List[str] = Field(..., description="Key skills that will be gained from this roadmap")
    tasks: List[TaskSchema] = Field(..., description="List of structured tasks in chronological learning order")
