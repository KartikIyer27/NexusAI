import re


def normalize_question(query: str) -> str:

    query = " ".join(query.lower().split())

    query = re.sub(
        r"^(?:can|could|would|will) you\s+",
        "",
        query,
    )

    query = re.sub(r"^please\s+", "", query)

    return query.rstrip("?.!").strip()


def is_generic_follow_up(query: str) -> bool:

    query = normalize_question(query)

    patterns = [
        r"(?:give|provide|show)(?: me)? "
        r"(?:an? |some )?examples?",

        r"explain(?: it| this| that)? "
        r"(?:using|with) (?:an? |some )?examples?",

        r"(?:explain|describe|clarify)"
        r"(?: it| this| that)?"
        r"(?: more| in detail| in more detail)?",

        r"tell me more",
        r"elaborate(?: further)?",
        r"expand on (?:it|this|that)",
        r"why",
        r"how",
        r"examples?",
        r"more examples",
    ]

    return any(
        re.fullmatch(pattern, query)
        for pattern in patterns
    )


def is_context_dependent(query: str) -> bool:

    if is_generic_follow_up(query):
        return True

    reference_pattern = (
        r"\b(it|its|this|that|these|those|they|them|"
        r"former|latter|above|previous|same)\b"
    )

    if re.search(
        reference_pattern,
        query.lower(),
    ):
        return True

    return bool(
        re.search(
            r"^(what|how) about\b",
            query.lower().strip(),
        )
    )


def rewrite_query(
    query: str,
    history: list[dict],
) -> str:

    query = query.strip()

    if not history:
        return query

    if not is_context_dependent(query):
        return query

    previous_questions = [
        message["content"].strip()
        for message in history
        if message.get("role") == "user"
        and message.get("content", "").strip()
    ]

    if not previous_questions:
        return query

    reference_question = next(
        (
            question
            for question in reversed(previous_questions)
            if not is_context_dependent(question)
        ),
        previous_questions[-1],
    )

    if is_generic_follow_up(query):
        return reference_question

    return f"{reference_question}\n{query}"