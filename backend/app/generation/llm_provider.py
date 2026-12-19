import logging

import http
from google import genai
from google.genai import types, errors

from backend.app.core.config import settings


logger = logging.getLogger("uvicorn.error")


def generate_text(
    system_instruction: str,
    user_prompt: str,
    response_mime_type: str | None = None,
    thinking_level: str | None = None,
    max_output_tokens: int = 4096,
    model_name: str | None = None,
) -> str:

    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured in .env"
        )

    model = model_name or settings.gemini_model

    http_options = None

    if thinking_level is not None:

        http_options = types.HttpOptions(
            timeout=35000,
            retry_options=types.HttpRetryOptions(
                attempts=2,
                initial_delay=1.0,
                max_delay=3.0,
                exp_base=2.0,
                http_status_codes=[
                    408,
                    500,
                    502,
                    503,
                    504,
                ],
            ),
        )

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=http_options,
    )

    thinking_config = None

    if thinking_level is not None:

        thinking_config = types.ThinkingConfig(
            thinking_level=types.ThinkingLevel[
                thinking_level.upper()
            ],
        )

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.0,
        max_output_tokens=max_output_tokens,
        response_mime_type=response_mime_type,
        thinking_config=thinking_config,
    )

    try:

        response = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=config,
        )

    except errors.APIError as exc:

        code = getattr(exc, "code", None)

        logger.error(
            "[GEMINI ERROR] Model: %s | HTTP code: %s",
            model,
            code,
        )

        if code == 429:

            raise RuntimeError(
                "Gemini API rate limit or quota exceeded. "
                "Please try again later."
            ) from exc

        if code in {500, 502, 503, 504}:

            raise RuntimeError(
                "Gemini service is temporarily unavailable."
            ) from exc

        raise RuntimeError(
            f"Gemini API request failed. HTTP code: {code}"
        ) from exc

    except http.TimeoutException as exc:

        logger.warning(
            "[GEMINI] Request timed out."
        )

        raise RuntimeError(
            "Gemini response timed out. Please retry."
        ) from exc

    except http.TransportError as exc:

        logger.warning(
            "[GEMINI] Network connection failed."
        )

        raise RuntimeError(
            "Unable to connect to Gemini."
        ) from exc

    finally:

        client.close()

    if response.usage_metadata is not None:

        usage = response.usage_metadata

        logger.info(
            "[GEMINI] Model: %s | Thinking: %s | "
            "Input tokens: %s | Output tokens: %s | "
            "Thinking tokens: %s",
            model,
            thinking_level or "default",
            usage.prompt_token_count,
            usage.candidates_token_count,
            getattr(usage, "thoughts_token_count", None),
        )

    if not response.text:

        raise RuntimeError(
            "Gemini returned an empty response."
        )

    return response.text