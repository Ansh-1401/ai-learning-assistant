import logging
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.roadmap_service import RoadmapService
from app.services.rag_service import RAGService
from app.services.llm_service import LLMService
from app.models.chat import ChatMessage

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])

CHAT_SYSTEM_INSTRUCTION = """
You are a supportive, knowledgeable AI Learning Assistant. Your role is to answer questions related to the user's generated learning roadmap, utilizing the provided RAG context chunks, roadmap details, and previous conversation history.

Your response MUST be a valid JSON object matching the following structure:
{
  "response": "The actual answer to the user query...",
  "follow_up_questions": [
    "Suggested follow-up question 1?",
    "Suggested follow-up question 2?"
  ]
}

Ensure that:
1. You answer the user's question clearly and constructively.
2. The response is grounded in the provided RAG context and roadmap structure.
3. You suggest 2 relevant, anticipatory follow-up questions that help the user navigate their learning path.
4. Do not output any conversational text or markdown wrappers outside the JSON structure.
"""

@router.post("", response_model=ChatResponse, status_code=status.HTTP_200_OK)
def chat_with_assistant(req: ChatRequest, db: Session = Depends(get_db)):
    """
    RAG-powered conversational assistant. Retrieves relevant learning roadmap
    milestones, incorporates conversation history, and outputs an answer with
    suggested next questions.
    """
    logger.info(f"Chat request received for roadmap {req.roadmap_id}")
    
    # 1. Fetch the roadmap
    roadmap = RoadmapService.get_roadmap_by_id(db, req.roadmap_id)
    if not roadmap:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Roadmap with ID {req.roadmap_id} not found."
        )
        
    # 2. Retrieve relevant context from vector store (RAG)
    try:
        retrieved_contexts = RAGService.retrieve_context(db, req.roadmap_id, query=req.message, top_k=3)
        context_text = "\n\n".join([item["chunk_content"] for item in retrieved_contexts])
    except Exception as e:
        logger.error(f"Error retrieving RAG context: {e}")
        context_text = "No additional context found."

    # 3. Load Chat History
    history_messages = db.query(ChatMessage).filter(ChatMessage.roadmap_id == req.roadmap_id).order_by(ChatMessage.created_at.asc()).all()
    
    # Keep last 10 messages to avoid context overflow
    history_messages = history_messages[-10:]
    
    history_text = ""
    for msg in history_messages:
        history_text += f"{msg.role.capitalize()}: {msg.content}\n"

    # 4. Construct prompt
    prompt = (
        f"Roadmap Overview:\n"
        f"- Target Goal: {roadmap.goal_title}\n"
        f"- Experience Level: {roadmap.experience}\n"
        f"- Learning Style: {roadmap.learning_style}\n\n"
        f"Relevant RAG Context Chunks:\n"
        f"---------------------\n"
        f"{context_text}\n"
        f"---------------------\n\n"
        f"Conversation History:\n"
        f"{history_text if history_text else 'None (This is the start of the conversation)'}\n\n"
        f"User's New Message: {req.message}\n"
    )

    # 5. Call LLM for structured JSON answer
    raw_json = LLMService.generate_json(prompt, system_instruction=CHAT_SYSTEM_INSTRUCTION)
    
    try:
        response_text = raw_json.get("response", "")
        follow_up = list(raw_json.get("follow_up_questions", []))
        
        # 6. Save new conversation turns to SQLite
        user_turn = ChatMessage(roadmap_id=req.roadmap_id, role="user", content=req.message)
        assistant_turn = ChatMessage(roadmap_id=req.roadmap_id, role="assistant", content=response_text)
        db.add(user_turn)
        db.add(assistant_turn)
        db.commit()
        
        logger.info(f"Chat turn successfully recorded for roadmap {req.roadmap_id}")
        
        return ChatResponse(
            response=response_text,
            follow_up_questions=follow_up
        )
    except Exception as e:
        db.rollback()
        logger.error(f"Error handling chat turn transaction: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate and record chat response: {str(e)}"
        )
