from pydantic import BaseModel, Field, model_validator
from typing import List, Optional

class ProjectRecommendRequest(BaseModel):
    roadmap_id: Optional[str] = Field(None, description="UUID of the roadmap to recommend a project for")
    goal_title: Optional[str] = Field(None, description="Career goal title (required if roadmap_id is not provided)", examples=["Backend Developer"])
    skills: Optional[List[str]] = Field(None, description="List of skills (required if roadmap_id is not provided)", examples=[["Python", "FastAPI", "SQL"]])

    @model_validator(mode="after")
    def validate_request_parameters(self):
        if not self.roadmap_id:
            if not self.goal_title or not self.skills:
                raise ValueError("Must provide either 'roadmap_id' OR both 'goal_title' and 'skills'.")
        return self

class ProjectResponse(BaseModel):
    title: str = Field(..., description="Title of the recommended project")
    difficulty: str = Field(..., description="Difficulty level, e.g., 'Beginner', 'Intermediate', 'Advanced'")
    estimated_hours: int = Field(..., description="Estimated hours to complete the project")
    tech_stack: List[str] = Field(..., description="The recommended technologies to build the project")
    features: List[str] = Field(..., description="List of core features to implement in the project")
    why_this_project: str = Field(..., description="Explanation of why this project is suitable for learning")
