import pytest
from app.services.rag_service import compute_cosine_similarity

def test_compute_cosine_similarity():
    # Parallel vectors -> similarity 1.0
    v1 = [1.0, 2.0, 3.0]
    v2 = [2.0, 4.0, 6.0]
    assert pytest.approx(compute_cosine_similarity(v1, v2), 0.0001) == 1.0

    # Orthogonal vectors -> similarity 0.0
    v1 = [1.0, 0.0, 0.0]
    v2 = [0.0, 1.0, 0.0]
    assert pytest.approx(compute_cosine_similarity(v1, v2), 0.0001) == 0.0

    # Opposite vectors -> similarity -1.0
    v1 = [1.0, -1.0, 2.0]
    v2 = [-1.0, 1.0, -2.0]
    assert pytest.approx(compute_cosine_similarity(v1, v2), 0.0001) == -1.0

    # Zero vectors -> similarity 0.0 (safe division check)
    v1 = [0.0, 0.0, 0.0]
    v2 = [1.0, 2.0, 3.0]
    assert compute_cosine_similarity(v1, v2) == 0.0
    
    # Generic vectors
    v1 = [1.0, 1.0]
    v2 = [1.0, 0.0]
    # cos(45 deg) = sqrt(2)/2 ~ 0.7071
    assert pytest.approx(compute_cosine_similarity(v1, v2), 0.0001) == 0.7071
