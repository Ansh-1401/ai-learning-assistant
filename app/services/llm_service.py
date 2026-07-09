import re
import json
import logging
from typing import Dict, Any, List
import google.generativeai as genai
from openai import OpenAI
from fastapi import HTTPException, status
from app.core.config import settings

logger = logging.getLogger(__name__)

# Initialize LLM Clients
gemini_available = False
openai_available = False
groq_available = False
groq_client = None

if settings.GEMINI_API_KEY:
    try:
        genai.configure(api_key=settings.GEMINI_API_KEY)
        gemini_available = True
    except Exception as e:
        logger.error(f"Failed to configure Gemini client: {e}")

if settings.OPENAI_API_KEY:
    try:
        openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
        openai_available = True
    except Exception as e:
        logger.error(f"Failed to configure OpenAI client: {e}")

if settings.GROQ_API_KEY:
    try:
        groq_client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=settings.GROQ_API_KEY
        )
        groq_available = True
    except Exception as e:
        logger.error(f"Failed to configure Groq client: {e}")


def extract_json_from_text(text: str) -> Dict[str, Any]:
    """
    Robustly extracts and parses JSON from LLM output, handling markdown blocks
    and raw text output.
    """
    cleaned_text = text.strip()
    
    # Try parsing directly
    try:
        return json.loads(cleaned_text)
    except json.JSONDecodeError:
        pass
    
    # Try parsing from markdown block ```json ... ```
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Try parsing from list block ```json [...] ``` (for array responses if any)
    match_arr = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', cleaned_text, re.DOTALL)
    if match_arr:
        try:
            return {"items": json.loads(match_arr.group(1).strip())}
        except json.JSONDecodeError:
            pass
            
    # Try finding the first '{' and last '}'
    start = cleaned_text.find('{')
    end = cleaned_text.rfind('}')
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(cleaned_text[start:end+1].strip())
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse a valid JSON structure from LLM response: {text[:200]}...")


class LLMService:
    @staticmethod
    def _verify_client():
        """Verifies if the configured client is available, otherwise throws a 503 error."""
        provider = settings.LLM_PROVIDER
        if provider == "gemini" and not gemini_available:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Gemini API Key is not set or configured. Please set GEMINI_API_KEY in your env file."
            )
        elif provider == "openai" and not openai_available:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OpenAI API Key is not set or configured. Please set OPENAI_API_KEY in your env file."
            )
        elif provider == "groq" and not groq_available:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Groq API Key is not set or configured. Please set GROQ_API_KEY in your env file."
            )

    @classmethod
    def get_embedding(cls, text: str) -> List[float]:
        """
        Generates a vector embedding for the input text using the active LLM provider.
        """
        provider = settings.LLM_PROVIDER
        
        # Groq does not support embeddings. Fallback to Gemini/OpenAI if configured.
        if provider == "groq":
            if gemini_available:
                provider = "gemini"
            elif openai_available:
                provider = "openai"
            else:
                raise ValueError("No dense embedding provider available under Groq configuration.")

        try:
            if provider == "gemini":
                # Using Gemini's embedding-001 model
                response = genai.embed_content(
                    model="models/embedding-001",
                    content=text,
                    task_type="retrieval_document"
                )
                return response['embedding']
            else:
                # Using OpenAI's text-embedding-3-small
                response = openai_client.embeddings.create(
                    input=[text],
                    model="text-embedding-3-small"
                )
                return response.data[0].embedding
        except Exception as e:
            logger.error(f"Failed to generate embedding via {provider}: {e}")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to generate embedding from AI provider: {str(e)}"
            )

    @classmethod
    def generate_json(cls, prompt: str, system_instruction: str = None) -> Dict[str, Any]:
        """
        Generates structured JSON output from the LLM, implementing retries and fallback parsing.
        """
        cls._verify_client()
        provider = settings.LLM_PROVIDER
        
        max_retries = 3
        last_error = None

        for attempt in range(max_retries):
            try:
                if provider == "gemini":
                    # Use gemini-1.5-flash for structured response
                    model = genai.GenerativeModel(
                        model_name="gemini-1.5-flash",
                        system_instruction=system_instruction
                    )
                    
                    response = model.generate_content(
                        prompt,
                        generation_config=genai.types.GenerationConfig(
                            response_mime_type="application/json"
                        )
                    )
                    return extract_json_from_text(response.text)
                elif provider == "groq":
                    # Use Groq OpenAI-compatible client
                    messages = []
                    if system_instruction:
                        messages.append({"role": "system", "content": system_instruction})
                    messages.append({"role": "user", "content": prompt})

                    response = groq_client.chat.completions.create(
                        model=settings.GROQ_MODEL,
                        messages=messages,
                        response_format={"type": "json_object"}
                    )
                    return extract_json_from_text(response.choices[0].message.content)
                else:
                    # Use gpt-4o-mini
                    messages = []
                    if system_instruction:
                        messages.append({"role": "system", "content": system_instruction})
                    messages.append({"role": "user", "content": prompt})

                    response = openai_client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=messages,
                        response_format={"type": "json_object"}
                    )
                    return extract_json_from_text(response.choices[0].message.content)
            except Exception as e:
                last_error = e
                logger.warning(f"LLM call failed (attempt {attempt + 1}/{max_retries}): {e}")
        
        logger.error(f"All LLM generation retries failed. Last error: {last_error}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to get a valid response from the LLM after retries. Error: {str(last_error)}"
        )

    @classmethod
    def generate_text(cls, system_instruction: str, messages: List[Dict[str, str]]) -> str:
        """
        Generates plain text response, primarily used for conversational chat.
        """
        cls._verify_client()
        provider = settings.LLM_PROVIDER

        try:
            if provider == "gemini":
                # Convert messages format to Gemini format (role: user/model)
                gemini_contents = []
                for msg in messages:
                    role = "user" if msg["role"] == "user" else "model"
                    gemini_contents.append({"role": role, "parts": [msg["content"]]})
                
                model = genai.GenerativeModel(
                    model_name="gemini-1.5-flash",
                    system_instruction=system_instruction
                )
                response = model.generate_content(gemini_contents)
                return response.text
            elif provider == "groq":
                formatted_messages = [{"role": "system", "content": system_instruction}] + messages
                response = groq_client.chat.completions.create(
                    model=settings.GROQ_MODEL,
                    messages=formatted_messages
                )
                return response.choices[0].message.content
            else:
                formatted_messages = [{"role": "system", "content": system_instruction}] + messages
                response = openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=formatted_messages
                )
                return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Failed to generate chat response: {e}")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"AI service error during chat: {str(e)}"
            )
