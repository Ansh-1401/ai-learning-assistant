from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.schemas.project import ProjectRecommendRequest, ProjectResponse
from app.services.project_service import ProjectService

router = APIRouter(prefix="/project", tags=["Project"])

@router.post("", response_model=ProjectResponse, status_code=status.HTTP_200_OK)
def recommend_project(req: ProjectRecommendRequest, db: Session = Depends(get_db)):
    """
    Recommends a suitable hands-on learning project.
    Accepts either 'roadmap_id' OR both 'goal_title' and 'skills'.
    """
    return ProjectService.recommend_project(db, req)
