
from google import genai
from google.genai import types, errors

from backend.app.core.config import settings


def generate_text(
    system_instruction: str,
    user_prompt: str,
    response_mime_type: str | None = None,
) -> str:

    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured in .env"
        )

    client = genai.Client(
        api_key=settings.gemini_api_key
    )

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.0,
        max_output_tokens=4096,
        response_mime_type=response_mime_type,
    )

    try:
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=user_prompt,
            config=config,
        )

    except errors.ServerError as exc:
        raise RuntimeError(
            "Gemini is temporarily unavailable. Please try again later."
        ) from exc

    if not response.text:
        raise RuntimeError(
            "Gemini returned an empty response."
        )

    return response.text
