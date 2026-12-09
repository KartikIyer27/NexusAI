
from backend.app.retrieval.similarity import cosine_similarity


# Identical vectors
assert abs(
    cosine_similarity([1, 0], [1, 0]) - 1.0
) < 1e-6

# Orthogonal vectors
assert abs(
    cosine_similarity([1, 0], [0, 1]) - 0.0
) < 1e-6

# Opposite vectors
assert abs(
    cosine_similarity([1, 0], [-1, 0]) - (-1.0)
) < 1e-6

# Different dimensions should raise an error
try:
    cosine_similarity([1, 2], [1, 2, 3])
    raise AssertionError("Expected ValueError")
except ValueError:
    pass

print("Cosine similarity tests passed!")
