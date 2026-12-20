
import json
import re
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from backend.app.generation.llm_provider import generate_text
from backend.app.ingestion.postgres_storage import (
    load_postgres_chunks as load_chunks,
)
from backend.app.evaluation.models import EvaluationQuestion


QuestionCategory = Literal[
    "factual",
    "conceptual",
    "multi_hop",
    "unanswerable",
]


class GeneratedQuestion(BaseModel):
    query: str = Field(min_length=3)
    category: QuestionCategory
    evidence: list[str] = Field(default_factory=list)


class GeneratedQuestionResponse(BaseModel):
    questions: list[GeneratedQuestion] = Field(default_factory=list)


SYSTEM_INSTRUCTION = """
You are an expert dataset designer for evaluating
Retrieval-Augmented Generation (RAG) systems.

Generate high-quality evaluation questions using only the
supplied document chunks.

Generate questions in these four categories:

1. factual:
   Tests specific facts or information.

2. conceptual:
   Tests understanding of an idea or concept.

3. multi_hop:
   Requires combining information from multiple chunks.

4. unanswerable:
   Cannot be answered using the supplied document.

Rules:

- Use only information from the supplied chunks.
- Keep questions natural and unambiguous.
- Do not invent facts.
- Do not use outside knowledge.
- For factual and conceptual questions, provide exact evidence
  copied from the source chunks.
- For multi_hop questions, provide evidence from at least
  two different chunks.
- For unanswerable questions, provide an empty evidence list.
- Do not generate duplicate or nearly identical questions.

Return ONLY a valid JSON object matching this structure:

{
    "questions": [
        {
            "query": "Question text",
            "category": "factual",
            "evidence": ["Exact evidence text"]
        }
    ]
}

Do not wrap the JSON in Markdown code fences.
"""


def normalize_text(text: str) -> str:
    """
    Normalize whitespace for reliable evidence matching.

    Handles tabs, newlines, and repeated spaces.
    """
    return re.sub(r"\s+", " ", text).strip()


def parse_gemini_json(response_text: str) -> dict:
    """
    Parse Gemini's JSON response.

    Handles:
    - Plain JSON responses.
    - JSON wrapped in Markdown code fences.
    - Additional text surrounding a JSON object.
    """
    cleaned_text = response_text.strip()

    # Remove Markdown code fences if present.
    if cleaned_text.startswith("```"):
        cleaned_text = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned_text,
            count=1,
            flags=re.IGNORECASE,
        )

        cleaned_text = re.sub(
            r"\s*```$",
            "",
            cleaned_text,
            count=1,
        )

    try:
        return json.loads(cleaned_text)

    except json.JSONDecodeError:
        # Fallback: extract the outermost JSON object.
        start = cleaned_text.find("{")
        end = cleaned_text.rfind("}")

        if start == -1 or end == -1 or end <= start:
            raise ValueError(
                "No valid JSON object found in Gemini response."
            )

        return json.loads(cleaned_text[start:end + 1])


def generate_evaluation_questions(
    document_id: str,
    questions_per_category: int = 2,
) -> list[EvaluationQuestion]:
    """
    Generate candidate evaluation questions for a document.

    Questions are generated using Gemini and mapped to actual
    document chunks using their evidence quotations.

    All generated questions remain unverified until human review.
    """

    # --------------------------------------------------
    # 1. Validate input
    # --------------------------------------------------

    if not document_id.strip():
        raise ValueError("document_id cannot be empty.")

    if questions_per_category <= 0:
        raise ValueError(
            "questions_per_category must be positive."
        )

    # --------------------------------------------------
    # 2. Load document chunks
    # --------------------------------------------------

    chunks = load_chunks(document_id)

    if not chunks:
        raise ValueError(
            f"No chunks found for document '{document_id}'."
        )

    # --------------------------------------------------
    # 3. Prepare Gemini context
    # --------------------------------------------------

    chunk_context = [
        {
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
        }
        for chunk in chunks
    ]

    user_prompt = f"""
Generate {questions_per_category} questions for EACH
of the following categories:

1. factual
2. conceptual
3. multi_hop
4. unanswerable

Use only the supplied document chunks.

DOCUMENT CHUNKS:

{json.dumps(chunk_context, ensure_ascii=False, indent=2)}
"""

    # --------------------------------------------------
    # 4. Generate questions using Gemini
    # --------------------------------------------------

    response_text = generate_text(
    system_instruction=SYSTEM_INSTRUCTION,
    user_prompt=user_prompt,
    response_mime_type="application/json",
)

    # --------------------------------------------------
    # 5. Parse and validate Gemini response
    # --------------------------------------------------

    try:
        response_data = parse_gemini_json(response_text)

        parsed_response = (
            GeneratedQuestionResponse.model_validate(
                response_data
            )
        )

    except Exception as exc:
        raise ValueError(
            "Gemini returned an invalid evaluation question response."
        ) from exc

    # --------------------------------------------------
    # 6. Normalize original chunks
    # --------------------------------------------------

    normalized_chunks = {
        chunk.chunk_index: normalize_text(chunk.text)
        for chunk in chunks
    }

    # --------------------------------------------------
    # 7. Map evidence to original chunk indices
    # --------------------------------------------------

    evaluation_questions = []

    for generated in parsed_response.questions:

        relevant_chunk_ids = []

        for evidence_text in generated.evidence:

            normalized_evidence = normalize_text(evidence_text)

            if not normalized_evidence:
                continue

            for chunk_index, chunk_text in normalized_chunks.items():

                if normalized_evidence in chunk_text:

                    if chunk_index not in relevant_chunk_ids:
                        relevant_chunk_ids.append(chunk_index)

        # --------------------------------------------------
        # 8. Validate evidence for answerable questions
        # --------------------------------------------------

        if generated.category in {
            "factual",
            "conceptual",
            "multi_hop",
        }:

            if not relevant_chunk_ids:
                # Discard questions without mapped evidence.
                continue

        # Multi-hop questions need evidence from at least
        # two distinct chunks.
        if generated.category == "multi_hop":

            if len(relevant_chunk_ids) < 2:
                continue

        # Unanswerable questions must not have relevant chunks.
        if generated.category == "unanswerable":
            relevant_chunk_ids = []

        # --------------------------------------------------
        # 9. Create EvaluationQuestion objects
        # --------------------------------------------------

        evaluation_question = EvaluationQuestion(
            question_id=f"GEN-{uuid4().hex[:8]}",
            query=generated.query,
            category=generated.category,
            relevant_chunk_ids=relevant_chunk_ids,
            is_verified=False,
            source="gemini",
        )

        evaluation_questions.append(evaluation_question)

    return evaluation_questions
