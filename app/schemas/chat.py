from pydantic import BaseModel, Field
from typing import List

class ChatRequest(BaseModel):
    roadmap_id: str = Field(..., description="UUID of the roadmap to chat about")
    message: str = Field(..., description="The query or follow-up question for the AI assistant", examples=["Can I learn Docker before PostgreSQL?"])

class ChatResponse(BaseModel):
    response: str = Field(..., description="The generated response from the AI Learning Assistant based on RAG")
    follow_up_questions: List[str] = Field(default=[], description="Suggested follow-up questions the user might want to ask next")
