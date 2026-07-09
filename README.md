# AI Learning Assistant API

An AI-powered learning assistant backend service built with **FastAPI**, **SQLAlchemy (SQLite)**, **Pydantic**, and LLM connectors (supporting **Google Gemini**, **OpenAI**, and **Groq** with Llama 3.1). 

The service empowers developers by generating personalized learning roadmaps, recommending hands-on projects, answering follow-up questions through a session-aware Retrieval-Augmented Generation (RAG) system, and providing dynamic resource recommendations.

---

## Technical Architecture Overview

The application follows a clean, modular layer architecture:

```mermaid
graph TD
    Client[Client / Frontend] --> Routers[routers: roadmap, project, chat]
    Routers --> Services[services: roadmap_service, project_service, llm_service, rag_service]
    Services --> Models[models: SQLAlchemy SQLite Models]
    Services --> LLM[LLM API: Gemini / OpenAI]
    Models --> SQLite[(SQLite Database)]
```

### 1. Database Schema (`app/models/`)
- **`Roadmap`**: Represents a learning roadmap, storing meta configurations and the full generated JSON.
- **`RoadmapSkill`**: Normalized table linking roadmaps to required skills.
- **`RoadmapTask`** and **`RoadmapSubtask`**: Chronological milestones and actionable subtasks.
- **`ProjectRecommendation`**: Projects recommended for roadmaps or custom skills.
- **`ChatMessage`**: Persists conversation history per roadmap, enabling multi-turn follow-ups.
- **`RoadmapEmbedding`**: Chunks of roadmaps mapped to high-dimensional embedding vectors for the RAG engine.

### 2. Custom SQLite RAG Pipeline (`app/services/rag_service.py`)
Rather than relying on resource-intensive external vector databases or simple in-memory context dumps, this backend implements a lightweight **Custom Vector Store**:
- **Chunking**: Generates logical text blocks representing the roadmap overview and individual tasks.
- **Embedding / Vector Representation**: Generates dense vectors using Gemini `embedding-001` or OpenAI `text-embedding-3-small`.
- **Local TF-IDF Fallback Retriever**: If no Gemini or OpenAI credentials are provided (e.g. when using Groq standalone), the RAG pipeline automatically falls back to a custom **local TF-IDF sparse vector space model** written from scratch in pure Python. This performs document similarity search entirely locally, requiring zero external embedding API keys!
- **Storage**: Embeddings (dense or sparse vectors) are stored as JSON arrays in SQLite.
- **Retrieval**: Performs **Cosine Similarity** math in Python (using `numpy` with a pure Python fallback) to retrieve the top $K=3$ relevant chunks for any chat question.

---

## Setup & Installation

### Prerequisites
- Python 3.10+ (Bundled environment works successfully)
- An active API Key:
  - **Gemini API Key**: Obtain from [Google AI Studio](https://aistudio.google.com/) (Free tier available).
  - **Groq API Key**: Obtain from [Groq Console](https://console.groq.com/).
  - **OpenAI API Key**: (Optional fallback).

### Steps
1. **Clone/Copy Workspace**:
   Open terminal inside the project directory.

2. **Configure Environment Variables**:
   Create a `.env` file from the template:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and fill in your provider configurations.
   
   *For Gemini:*
   ```env
   GEMINI_API_KEY=your_actual_key_here
   LLM_PROVIDER=gemini
   ```
   
   *For Groq:*
   ```env
   GROQ_API_KEY=your_actual_key_here
   LLM_PROVIDER=groq
   GROQ_MODEL=llama3-8b-8192
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application**:
   ```bash
   python run.py
   ```
   The server will start at [http://127.0.0.1:8000](http://127.0.0.1:8000). Interactive API docs will be available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

---

## Prompt Design Decisions

1. **Structured JSON Output Constraints**:
   Both Gemini and OpenAI use system instructions coupled with schema output settings (like `response_mime_type="application/json"`) to ensure responses are strictly JSON-parseable.
2. **Robust Fault-Tolerant Parsing**:
   A custom regex-based parser in `llm_service.py` (`extract_json_from_text`) extracts and parses JSON even if the LLM wraps it in markdown blocks (e.g. ````json ... ````) or adds conversational prefixes.
3. **Conversational Context Integration**:
   For the chat service, the prompt dynamically stitches:
   - User profile (career goals, experience).
   - Top $K$ RAG context chunks matching the message.
   - Chronological conversation history (last 5 turns) loaded from SQLite.
   This ensures the model keeps context over multiple questions (e.g., *"Why did you recommend that first?"* referring to the previous answer).

---

## Assumptions Made

1. **Internet Access**: The backend requires outbound HTTP connections to talk to the Google Generative AI / OpenAI API endpoints.
2. **Local SQLite Persistence**: Data is saved locally in `./learning_assistant.db`. The database is automatically migrated and tables are created on startup.
3. **Embedding Vector Dimensions**: Gemini `text-embedding-004` outputs 768-dimension vectors, while OpenAI outputs 1536-dimension vectors. The database stores these as variable-size arrays so it handles both seamlessly.

---

## AI Tools & Frameworks Used

- **FastAPI**: Core ASGI backend framework.
- **Pydantic v2**: Pydantic settings and request/response model validation.
- **SQLAlchemy 2.0**: ORM for SQLite database handling.
- **Google Generative AI SDK**: High-level SDK for Gemini API integration.
- **NumPy**: Linear algebra calculation (vector norms, dot products) for RAG matching.
- **Pytest**: Automated unit testing.

---

## Verification & Automated Tests

All tests are fully mocked, enabling them to run cleanly without internet or API keys:
```bash
pytest tests/
```
Output:
```
tests\test_endpoints.py ....                                             [ 33%]
tests\test_llm_parsing.py .....                                          [ 75%]
tests\test_validation.py ..                                              [ 91%]
tests\test_vector_store.py .                                             [100%]
====================== 12 passed in 10.36s =======================
```

---

## Time Spent & Product Thinking Extra Features

- **Time Spent**: ~5.5 hours.
- **Extra Product Feature 1 - Conversation History**: Chat turns are persisted to SQLite, enabling multi-turn follow-up queries.
- **Extra Product Feature 2 - Resource Links**: Tasks in roadmaps include direct, curated URL recommendations to official docs, tutorials, or guides.
