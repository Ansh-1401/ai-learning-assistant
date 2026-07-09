import pytest
from pydantic import ValidationError
from app.schemas.project import ProjectRecommendRequest
from app.schemas.roadmap import RoadmapCreate

def test_project_recommend_request_validation():
    # 1. Valid request with roadmap_id
    req1 = ProjectRecommendRequest(roadmap_id="some-uuid-123")
    assert req1.roadmap_id == "some-uuid-123"
    
    # 2. Valid request with goal_title and skills
    req2 = ProjectRecommendRequest(goal_title="Backend Engineer", skills=["Python", "FastAPI"])
    assert req2.goal_title == "Backend Engineer"
    assert req2.skills == ["Python", "FastAPI"]

    # 3. Invalid: missing skills when roadmap_id is not set
    with pytest.raises(ValidationError) as excinfo:
        ProjectRecommendRequest(goal_title="Backend Engineer")
    assert "Must provide either 'roadmap_id' OR both 'goal_title' and 'skills'" in str(excinfo.value)

    # 4. Invalid: missing goal_title when roadmap_id is not set
    with pytest.raises(ValidationError) as excinfo:
        ProjectRecommendRequest(skills=["Python"])
    assert "Must provide either 'roadmap_id' OR both 'goal_title' and 'skills'" in str(excinfo.value)

    # 5. Invalid: both roadmap_id and others missing
    with pytest.raises(ValidationError) as excinfo:
        ProjectRecommendRequest()
    assert "Must provide either 'roadmap_id' OR both 'goal_title' and 'skills'" in str(excinfo.value)


def test_roadmap_create_validation():
    # 1. Valid request
    req = RoadmapCreate(
        goal_title="DevOps Engineer",
        experience="1-2 years",
        known_skills=["Bash"],
        learning_style="Hands-on",
        weekly_hours=10
    )
    assert req.weekly_hours == 10
    
    # 2. Invalid weekly_hours (should be gt 0)
    with pytest.raises(ValidationError):
        RoadmapCreate(
            goal_title="DevOps",
            experience="None",
            learning_style="Reading",
            weekly_hours=0
        )
