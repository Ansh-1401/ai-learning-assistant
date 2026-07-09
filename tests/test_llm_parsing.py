import pytest
from app.services.llm_service import extract_json_from_text

def test_extract_json_direct():
    text = '{"name": "FastAPI", "hours": 12}'
    data = extract_json_from_text(text)
    assert data == {"name": "FastAPI", "hours": 12}

def test_extract_json_markdown():
    text = """
Here is the requested roadmap:
```json
{
  "estimated_hours": 120,
  "skills": ["Python"]
}
```
Hope this helps!
"""
    data = extract_json_from_text(text)
    assert data == {"estimated_hours": 120, "skills": ["Python"]}

def test_extract_json_markdown_no_type():
    text = """
```
{
  "estimated_hours": 120,
  "skills": ["Python"]
}
```
"""
    data = extract_json_from_text(text)
    assert data == {"estimated_hours": 120, "skills": ["Python"]}

def test_extract_json_braces_only():
    text = """
Some introductory blurb.
{
  "estimated_hours": 120,
  "skills": ["Python"]
}
Some trailing blurb.
"""
    data = extract_json_from_text(text)
    assert data == {"estimated_hours": 120, "skills": ["Python"]}

def test_extract_json_malformed():
    text = "This is not JSON at all."
    with pytest.raises(ValueError) as excinfo:
        extract_json_from_text(text)
    assert "Could not parse a valid JSON structure from LLM response" in str(excinfo.value)
