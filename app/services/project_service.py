import logging
from typing import Optional
from sqlalchemy.orm import Session
from fastapi import HTTPException, status
from app.services.llm_service import LLMService
from app.services.roadmap_service import RoadmapService
from app.models.project import ProjectRecommendation
from app.schemas.project import ProjectRecommendRequest, ProjectResponse

logger = logging.getLogger(__name__)

PROJECT_SYSTEM_INSTRUCTION = """
You are an expert Software Architect and Technical Project Mentor.
Your goal is to recommend a hands-on learning project that helps the user practice and consolidate their learning.

You MUST respond with a valid JSON object ONLY. Do not include any conversational filler, markdown formatting blocks (like ```json), or explanatory text outside the JSON. The JSON structure must match the following schema:
{
  "title": "Task Management API",
  "difficulty": "Intermediate",
  "estimated_hours": 20,
  "tech_stack": ["FastAPI", "PostgreSQL", "Docker"],
  "features": ["JWT Authentication", "CRUD APIs", "Pagination"],
  "why_this_project": "Helps practice REST API development, database integration, and dockerization."
}

Guidelines for Recommendation:
1. Tailor the project difficulty, features, and tech stack to match the target career goal and the provided skills.
2. Select a project that is challenging but achievable within the estimated hours.
3. Suggest standard and relevant features that teach best practices (e.g., authentication, validation, error handling).
4. Provide a clear reasoning under 'why_this_project' linking the project to the skills the user wants to practice.
"""

class ProjectService:
    @classmethod
    def recommend_project(cls, db: Session, req: ProjectRecommendRequest) -> ProjectResponse:
        """
        Recommends a project based on either a roadmap_id or direct goal_title and skills input.
        Persists the recommendation in the database and returns it.
        """
        roadmap_id = req.roadmap_id
        goal_title = req.goal_title
        skills = req.skills

        # 1. If roadmap_id is provided, look up the roadmap details
        if roadmap_id:
            logger.info(f"Recommending project for roadmap_id: {roadmap_id}...")
            roadmap = RoadmapService.get_roadmap_by_id(db, roadmap_id)
            if not roadmap:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Roadmap with ID {roadmap_id} not found."
                )
            goal_title = roadmap.goal_title
            skills = [s.skill_name for s in roadmap.skills]
        else:
            logger.info(f"Recommending project for goal: '{goal_title}' with skills: {skills}...")

        # 2. Build LLM prompt
        prompt = (
            f"Please recommend a project for the following profile:\n"
            f"- Goal Career/Role: {goal_title}\n"
            f"- Target Skills to Practice: {', '.join(skills) if skills else 'General Backend'}\n"
        )

        # 3. Call LLM for structured JSON output
        raw_json = LLMService.generate_json(prompt, system_instruction=PROJECT_SYSTEM_INSTRUCTION)

        try:
            title = raw_json.get("title", "Untitled Project")
            difficulty = raw_json.get("difficulty", "Intermediate")
            estimated_hours = int(raw_json.get("estimated_hours", 20))
            tech_stack = list(raw_json.get("tech_stack", []))
            features = list(raw_json.get("features", []))
            why_this_project = raw_json.get("why_this_project", "")

            # 4. Save to Database
            db_project = ProjectRecommendation(
                roadmap_id=roadmap_id,
                goal_title=goal_title if not roadmap_id else None,
                title=title,
                difficulty=difficulty,
                estimated_hours=estimated_hours,
                tech_stack=tech_stack,
                features=features,
                why_this_project=why_this_project
            )
            db.add(db_project)
            db.commit()
            
            logger.info(f"Project recommended and persisted: '{title}' (ID: {db_project.id})")

            # 5. Return Response Schema
            return ProjectResponse(
                title=title,
                difficulty=difficulty,
                estimated_hours=estimated_hours,
                tech_stack=tech_stack,
                features=features,
                why_this_project=why_this_project
            )
            
        except Exception as e:
            db.rollback()
            logger.error(f"Error persisting project recommendation: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to generate and parse project recommendation: {str(e)}"
            )
