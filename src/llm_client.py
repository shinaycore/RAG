import re

import httpx

from config.logger import get_logger
from src.config import DEFAULT_CHAT_MODEL, get_settings
from src.errors import InvalidAPIKeyError, LLMUnavailableError, MissingAPIKeyError

log = get_logger(__name__)

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = DEFAULT_CHAT_MODEL

# Free chat models only, so a fallback never bills the user's key.
# "openrouter/free" routes to whichever free model is available.
FALLBACK_FREE_MODELS = [
    "nvidia/nemotron-3.5-lightning:free",
    "google/gemma-4-26b-a4b-it:free",
    "openrouter/free",
]


def clean_llm_output(text: str) -> str:
    """
    Strips chain-of-thought / thinking blocks from LLM output.

    Handles two patterns:
      1. DeepSeek / Qwen style:  <think>...</think> XML tags.
      2. Gemma style:  Prose block starting with "Here's a thinking process:"
         followed by a "Draft:" or "---" marker before the real answer.
    """
    if not text:
        return ""

    # Pattern 1: XML think tags
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    # Pattern 2: Prose thinking preamble
    thinking_starters = [
        r"Here'?s a thinking process:",
        r"Here is my thinking process:",
        r"Let me think through this[:\.]",
        r"Thinking process:",
        r"\*\*Thinking\*\*",
    ]
    for pattern in thinking_starters:
        match = re.search(pattern, cleaned, re.IGNORECASE)
        if match:
            remainder = cleaned[match.end() :]
            # Find where the actual answer starts
            answer_start = re.search(
                r"\n\s*(?:Draft:|Final Answer:|Answer:|-{3,}|\*{3,}|#{1,3} )",
                remainder,
            )
            if answer_start:
                extracted = remainder[answer_start.end() :].strip()
                # Remove a leading "Draft:" label if present
                cleaned = re.sub(r"^Draft:\s*", "", extracted).strip()
            break

    return cleaned.strip()


class LLMClient:
    """
    Async client for OpenRouter API with Bring-Your-Own-Key (BYOK) support
    and fast multi-model fallback.
    """

    def __init__(
        self,
        default_api_key: str | None = None,
        default_model: str | None = None,
        timeout: float | None = None,
        site_url: str | None = None,
        site_name: str | None = None,
    ):
        # None means "use the setting"; an empty key means "no server key".
        settings = get_settings()
        self.default_api_key = settings.openrouter_api_key if default_api_key is None else default_api_key
        self.default_model = default_model or settings.openrouter_model
        self.timeout = timeout or settings.llm_timeout_seconds
        self.site_url = site_url or settings.site_url
        self.site_name = site_name or settings.site_name

    async def generate_response(
        self,
        messages: list[dict[str, str]],
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2500,
    ) -> str:
        """
        Sends chat completion request to OpenRouter.
        Supports BYOK and automatic model fallbacks if upstream provider is overloaded.
        """
        active_key = api_key or self.default_api_key
        if not active_key:
            raise MissingAPIKeyError(
                "No OpenRouter API key provided. Please provide a key in the UI "
                "or set OPENROUTER_API_KEY in your .env file."
            )

        requested_model = model or self.default_model

        # On the server's own key, only free models may run: a visitor must not
        # be able to pick a paid model and bill the owner.
        allowed_on_server_key = {self.default_model, *FALLBACK_FREE_MODELS}
        if not api_key and requested_model not in allowed_on_server_key:
            log.warning(f"Model '{requested_model}' needs the user's own key; using the default.")
            requested_model = self.default_model

        candidate_models = [requested_model]
        for fb in FALLBACK_FREE_MODELS:
            if fb not in candidate_models:
                candidate_models.append(fb)

        headers = {
            "Authorization": f"Bearer {active_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.site_url,
            "X-Title": self.site_name,
        }

        last_error = None

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for current_model in candidate_models:
                log.info(f"Sending prompt to OpenRouter model: {current_model}")
                payload = {
                    "model": current_model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }

                try:
                    response = await client.post(
                        OPENROUTER_API_URL,
                        headers=headers,
                        json=payload,
                    )

                    if response.status_code == 401:
                        raise InvalidAPIKeyError("Invalid OpenRouter API key. Please check your key.")

                    data = response.json()

                    # Check for upstream provider error embedded in JSON
                    if "error" in data:
                        err_msg = data["error"].get("message", "Unknown upstream error")
                        log.warning(f"Model '{current_model}' returned error: {err_msg}. Trying fallback...")
                        last_error = RuntimeError(f"OpenRouter [{current_model}]: {err_msg}")
                        continue

                    choices = data.get("choices", [])
                    if not choices:
                        log.warning(f"Model '{current_model}' returned empty choices. Trying fallback...")
                        last_error = ValueError(f"Model '{current_model}' returned empty choices.")
                        continue

                    raw_content = choices[0]["message"].get("content")
                    if not raw_content:
                        log.warning(
                            f"Model '{current_model}' returned null/empty content. Trying fallback..."
                        )
                        last_error = ValueError(f"Model '{current_model}' returned null content.")
                        continue

                    content = clean_llm_output(raw_content)
                    return content

                except InvalidAPIKeyError:
                    raise
                except httpx.TimeoutException as e:
                    log.warning(f"Timeout on model '{current_model}'. Trying fallback...")
                    last_error = e
                except httpx.RequestError as e:
                    log.warning(f"Request error on model '{current_model}': {e}. Trying fallback...")
                    last_error = e
                except Exception as e:
                    log.warning(f"Error on model '{current_model}': {e}. Trying fallback...")
                    last_error = e

        raise LLMUnavailableError(f"All candidate models failed. Last error: {last_error}")
