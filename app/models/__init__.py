# Import all models to ensure they are registered with Base metadata
from app.models.roadmap import Roadmap, RoadmapSkill, RoadmapTask, RoadmapSubtask
from app.models.project import ProjectRecommendation
from app.models.chat import ChatMessage
from app.models.embedding import RoadmapEmbedding
