import logging
from typing import Dict, Any, Optional
from sqlalchemy.orm import Session
from fastapi import HTTPException, status
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService
from app.models.roadmap import Roadmap, RoadmapSkill, RoadmapTask, RoadmapSubtask
from app.schemas.roadmap import RoadmapCreate, RoadmapResponse, TaskSchema, SubtaskSchema

logger = logging.getLogger(__name__)

ROADMAP_SYSTEM_INSTRUCTION = """
You are an expert AI Technical Mentor specializing in software engineering education and curriculum design.
Your task is to generate a personalized learning roadmap for a user who wants to reach a specific career goal.

You MUST respond with a valid JSON object ONLY. Do not include any conversational filler, markdown formatting blocks (like ```json), or explanatory text outside the JSON. The JSON structure must match the following schema:
{
  "estimated_hours": 120,
  "skills": ["Skill1", "Skill2", "Skill3"],
  "tasks": [
    {
      "title": "Task Title",
      "estimated_hours": 15,
      "subtasks": [
        { "title": "Subtask Title 1" },
        { "title": "Subtask Title 2" }
      ],
      "resources": [
        "Resource Name 1 (URL if possible)",
        "Resource Name 2 (URL if possible)"
      ]
    }
  ]
}

Guidelines for Generation:
1. Tailor the content based on the user's experience level, known skills, learning style, and weekly hours.
2. If the user already knows some skills, do not include tasks to learn them from scratch; instead, build upon them.
3. Keep the total estimated hours realistic for the goal.
4. Ensure tasks are in chronological order (e.g. basics first, then framework, then database, then deployment).
5. For each task, suggest 1-3 high-quality learning resources (official documentation, tutorials, courses) with URLs if possible.
"""

class RoadmapService:
    @classmethod
    def generate_roadmap(cls, db: Session, req: RoadmapCreate) -> RoadmapResponse:
        """
        Generates a new personalized roadmap via LLM, persists it to the database,
        indexes it into the vector store for RAG, and returns the response schema.
        """
        logger.info(f"Generating learning roadmap for goal: '{req.goal_title}'...")
        
        prompt = (
            f"Please generate a learning roadmap for the following user profile:\n"
            f"- Target Goal: {req.goal_title}\n"
            f"- Current Experience: {req.experience}\n"
            f"- Known Skills: {', '.join(req.known_skills) if req.known_skills else 'None'}\n"
            f"- Learning Style: {req.learning_style}\n"
            f"- Weekly Available Hours: {req.weekly_hours} hours/week\n"
        )
        
        # 1. Generate JSON from LLM
        raw_json = LLMService.generate_json(prompt, system_instruction=ROADMAP_SYSTEM_INSTRUCTION)
        
        try:
            # Validate required top-level fields
            estimated_hours = int(raw_json.get("estimated_hours", 120))
            skills_list = list(raw_json.get("skills", []))
            tasks_list = list(raw_json.get("tasks", []))
            
            # 2. Persist to DB
            roadmap = Roadmap(
                goal_title=req.goal_title,
                experience=req.experience,
                learning_style=req.learning_style,
                weekly_hours=req.weekly_hours,
                estimated_hours=estimated_hours,
                raw_json=raw_json
            )
            db.add(roadmap)
            db.flush()  # Generate roadmap.id
            
            # Add skills
            for s_name in skills_list:
                db_skill = RoadmapSkill(roadmap_id=roadmap.id, skill_name=s_name)
                db.add(db_skill)
                
            # Add tasks and subtasks
            for t_idx, task_data in enumerate(tasks_list):
                task_title = task_data.get("title", "Untitled Task")
                task_hours = int(task_data.get("estimated_hours", 10))
                
                db_task = RoadmapTask(
                    roadmap_id=roadmap.id,
                    title=task_title,
                    estimated_hours=task_hours,
                    order_index=t_idx
                )
                db.add(db_task)
                db.flush()  # Generate db_task.id
                
                # Add subtasks
                subtasks_list = task_data.get("subtasks", [])
                for s_idx, sub_data in enumerate(subtasks_list):
                    sub_title = sub_data.get("title", "Untitled Subtask")
                    db_subtask = RoadmapSubtask(
                        task_id=db_task.id,
                        title=sub_title,
                        order_index=s_idx
                    )
                    db.add(db_subtask)

            db.commit()
            logger.info(f"Roadmap generated successfully in database with ID: {roadmap.id}")
            
            # 3. Index roadmap into RAG vector store
            try:
                # Refresh from DB to load relations
                db.refresh(roadmap)
                # Inject resources list since SQLAlchemy model doesn't store resources in separate tables (we keep it in raw_json/schema)
                for task in roadmap.tasks:
                    # Match task raw JSON by title to retrieve resources list
                    raw_task_match = next((t for t in raw_json.get("tasks", []) if t.get("title") == task.title), {})
                    task.resources = raw_task_match.get("resources", [])
                
                RAGService.index_roadmap(db, roadmap)
            except Exception as index_err:
                logger.error(f"Failed to index roadmap {roadmap.id} in vector store: {index_err}. Continuing anyway.")
            
            # 4. Format and return response
            formatted_tasks = []
            raw_tasks = raw_json.get("tasks", [])
            for task in roadmap.tasks:
                formatted_subtasks = [SubtaskSchema(title=sub.title) for sub in task.subtasks]
                # Match task raw JSON by title to retrieve resources list securely
                raw_task_match = next((t for t in raw_tasks if t.get("title") == task.title), {})
                task_resources = raw_task_match.get("resources", [])
                
                formatted_tasks.append(TaskSchema(
                    title=task.title,
                    estimated_hours=task.estimated_hours,
                    subtasks=formatted_subtasks,
                    resources=task_resources
                ))
                
            return RoadmapResponse(
                roadmap_id=roadmap.id,
                estimated_hours=roadmap.estimated_hours,
                skills=skills_list,
                tasks=formatted_tasks
            )

        except Exception as e:
            db.rollback()
            logger.error(f"Error persisting roadmap to database: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to generate and parse roadmap: {str(e)}"
            )

    @classmethod
    def get_roadmap_by_id(cls, db: Session, roadmap_id: str) -> Optional[Roadmap]:
        """
        Retrieves a roadmap from the database by its UUID.
        """
        roadmap = db.query(Roadmap).filter(Roadmap.id == roadmap_id).first()
        if roadmap:
            # Map resources from raw_json back to tasks for schema serialization
            raw_tasks = roadmap.raw_json.get("tasks", [])
            for task in roadmap.tasks:
                raw_task_match = next((t for t in raw_tasks if t.get("title") == task.title), {})
                task.resources = raw_task_match.get("resources", [])
        return roadmap
