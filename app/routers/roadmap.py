from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.schemas.roadmap import RoadmapCreate, RoadmapResponse
from app.services.roadmap_service import RoadmapService

router = APIRouter(prefix="/roadmap", tags=["Roadmap"])

@router.post("", response_model=RoadmapResponse, status_code=status.HTTP_201_CREATED)
def create_roadmap(req: RoadmapCreate, db: Session = Depends(get_db)):
    """
    Generates a personalized learning roadmap based on goal, experience, skills,
    learning style, and weekly hour commitment. Automatically indexes the roadmap
    for RAG-based chat.
    """
    return RoadmapService.generate_roadmap(db, req)
