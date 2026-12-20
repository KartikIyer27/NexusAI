
from backend.app.evaluation.review_service import (
    validate_chunk_ids,
    validate_evidence,
)


# 1. Factual question: one chunk is sufficient.
validate_evidence("factual", [10])

# 2. Conceptual question: one chunk is sufficient.
validate_evidence("conceptual", [10])

# 3. Multi-hop: two distinct chunks are required.
validate_evidence("multi_hop", [10, 20])

# 4. Unanswerable: evidence must be empty.
validate_evidence("unanswerable", [])

# 5. Duplicate IDs are removed.
assert validate_chunk_ids([10, 10, 20]) == [10, 20]

# 6. Invalid cases must raise ValueError.
invalid_cases = [
    ("factual", []),
    ("multi_hop", [10]),
    ("unanswerable", [10]),
]

for category, chunk_ids in invalid_cases:
    try:
        validate_evidence(category, chunk_ids)
        raise AssertionError(
            f"Expected validation failure: {category}, {chunk_ids}"
        )
    except ValueError:
        pass

# 7. Negative chunk IDs must be rejected.
try:
    validate_chunk_ids([-1, 10])
    raise AssertionError("Negative chunk ID was accepted.")
except ValueError:
    pass

print("All review validation tests passed!")
