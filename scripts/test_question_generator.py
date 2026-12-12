
from backend.app.evaluation.question_generator import (
    generate_evaluation_questions,
)

DOCUMENT_ID = "4468c3d8-fe42-4f2c-9047-b7f401dd150f"

questions = generate_evaluation_questions(
    document_id=DOCUMENT_ID,
    questions_per_category=2,
)

print(f"\nGenerated {len(questions)} questions\n")

for question in questions:
    print("-" * 70)
    print("Question ID:", question.question_id)
    print("Question:", question.query)
    print("Category:", question.category)
    print("Relevant chunks:", question.relevant_chunk_ids)
    print("Verified:", question.is_verified)
    print("Source:", question.source)

print("\n" + "=" * 70)
print("CATEGORY SUMMARY")

for category in ["factual", "conceptual", "multi_hop", "unanswerable"]:
    count = sum(q.category == category for q in questions)
    print(f"{category}: {count}")
