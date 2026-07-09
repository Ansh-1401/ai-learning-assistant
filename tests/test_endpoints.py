import os
import sys
from unittest.mock import patch, MagicMock

# Prioritize local package imports in tests
local_package_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "package"))
if os.path.exists(local_package_dir):
    sys.path.insert(0, local_package_dir)

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# Import all models to ensure they are registered in the test metadata
import app.models

# Setup test database (in-memory SQLite)
from app.core.database import Base, get_db
from app.main import app

SQLALCHEMY_DATABASE_URL = "sqlite:///:memory:"
engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create tables in the test database
Base.metadata.create_all(bind=engine)

def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()

# Override the database dependency in FastAPI app
app.dependency_overrides[get_db] = override_get_db

client = TestClient(app)


# --- MOCK DATA ---

MOCK_ROADMAP_LLM_RESPONSE = {
    "estimated_hours": 100,
    "skills": ["Python", "FastAPI", "SQL"],
    "tasks": [
        {
            "title": "Learn FastAPI Basics",
            "estimated_hours": 10,
            "subtasks": [{"title": "Routing"}, {"title": "Dependency Injection"}],
            "resources": ["FastAPI Tutorial: https://fastapi.tiangolo.com/tutorial/"]
        },
        {
            "title": "Learn SQL & databases",
            "estimated_hours": 15,
            "subtasks": [{"title": "Select Queries"}, {"title": "Joins"}],
            "resources": ["PostgreSQL Tutorial"]
        }
    ]
}

MOCK_PROJECT_LLM_RESPONSE = {
    "title": "Task Management API",
    "difficulty": "Intermediate",
    "estimated_hours": 20,
    "tech_stack": ["FastAPI", "SQLite"],
    "features": ["CRUD Tasks", "User Sign-up"],
    "why_this_project": "Perfect to practice database relationships."
}

MOCK_CHAT_LLM_RESPONSE = {
    "response": "Yes, learning SQL before FastAPI is highly recommended because it helps understand databases.",
    "follow_up_questions": [
        "Do you want a tutorial on SQL basics?",
        "Should we recommend a project using SQL?"
    ]
}

MOCK_EMBEDDING = [0.1] * 768  # 768-dimensional mock vector


# --- TESTS ---

def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


@patch("app.services.llm_service.LLMService.get_embedding")
@patch("app.services.llm_service.LLMService.generate_json")
def test_create_roadmap(mock_generate_json, mock_get_embedding):
    # Setup mocks
    mock_generate_json.return_value = MOCK_ROADMAP_LLM_RESPONSE
    mock_get_embedding.return_value = MOCK_EMBEDDING

    request_data = {
        "goal_title": "Backend Developer",
        "experience": "Less than 1 year",
        "known_skills": ["Python"],
        "learning_style": "Project Based",
        "weekly_hours": 10
    }
    
    response = client.post("/roadmap", json=request_data)
    assert response.status_code == 201
    
    res_data = response.json()
    assert "roadmap_id" in res_data
    assert res_data["estimated_hours"] == 100
    assert "FastAPI" in res_data["skills"]
    assert len(res_data["tasks"]) == 2
    assert res_data["tasks"][0]["title"] == "Learn FastAPI Basics"
    assert res_data["tasks"][0]["resources"] == ["FastAPI Tutorial: https://fastapi.tiangolo.com/tutorial/"]


@patch("app.services.llm_service.LLMService.generate_json")
def test_recommend_project_with_skills(mock_generate_json):
    mock_generate_json.return_value = MOCK_PROJECT_LLM_RESPONSE

    request_data = {
        "goal_title": "Backend Developer",
        "skills": ["Python", "FastAPI"]
    }
    
    response = client.post("/project", json=request_data)
    assert response.status_code == 200
    
    res_data = response.json()
    assert res_data["title"] == "Task Management API"
    assert res_data["difficulty"] == "Intermediate"
    assert res_data["tech_stack"] == ["FastAPI", "SQLite"]


@patch("app.services.llm_service.LLMService.get_embedding")
@patch("app.services.llm_service.LLMService.generate_json")
def test_chat_and_rag(mock_generate_json, mock_get_embedding):
    # 1. Create a roadmap first to have a valid roadmap_id in the database
    mock_generate_json.return_value = MOCK_ROADMAP_LLM_RESPONSE
    mock_get_embedding.return_value = MOCK_EMBEDDING

    create_res = client.post("/roadmap", json={
        "goal_title": "Backend Developer",
        "experience": "Less than 1 year",
        "learning_style": "Project Based",
        "weekly_hours": 10
    })
    roadmap_id = create_res.json()["roadmap_id"]

    # 2. Reset and update mocks for Chat response
    mock_generate_json.reset_mock()
    mock_generate_json.return_value = MOCK_CHAT_LLM_RESPONSE

    chat_request = {
        "roadmap_id": roadmap_id,
        "message": "Should I learn SQL first?"
    }

    response = client.post("/chat", json=chat_request)
    assert response.status_code == 200
    
    res_data = response.json()
    assert "SQL" in res_data["response"]
    assert len(res_data["follow_up_questions"]) == 2
    assert res_data["follow_up_questions"][0] == "Do you want a tutorial on SQL basics?"
