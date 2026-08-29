import os
import re
import httpx
from dotenv import load_dotenv
from config.logger import get_logger

load_dotenv()
log = get_logger(__name__)

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
# DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "voyageai/rerank-2.5")

# Fast, reliable free models on OpenRouter
FALLBACK_FREE_MODELS = [
    "openai/gpt-oss-120b",
    "voyageai/rerank-2.5",
    "openrouter/free",
    "nvidia/nemotron-3.5-lightning:free",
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
            remainder = cleaned[match.end():]
            # Find where the actual answer starts
            answer_start = re.search(
                r"\n\s*(?:Draft:|Final Answer:|Answer:|-{3,}|\*{3,}|#{1,3} )",
                remainder,
            )
            if answer_start:
                extracted = remainder[answer_start.end():].strip()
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
        default_model: str = DEFAULT_MODEL,
        timeout: float = 25.0,
    ):
        self.default_api_key = default_api_key or os.getenv("OPENROUTER_API_KEY", "")
        self.default_model = default_model
        self.timeout = timeout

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
            raise ValueError(
                "No OpenRouter API key provided. Please provide a key in the UI "
                "or set OPENROUTER_API_KEY in your .env file."
            )

        requested_model = model or self.default_model

        candidate_models = [requested_model]
        for fb in FALLBACK_FREE_MODELS:
            if fb not in candidate_models:
                candidate_models.append(fb)

        headers = {
            "Authorization": f"Bearer {active_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.getenv("SITE_URL", "http://localhost:8000"),
            "X-Title": os.getenv("SITE_NAME", "Multi-PDF-RAG"),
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
                        raise PermissionError("Invalid OpenRouter API Key. Please verify your key.")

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
                        log.warning(f"Model '{current_model}' returned null/empty content. Trying fallback...")
                        last_error = ValueError(f"Model '{current_model}' returned null content.")
                        continue

                    content = clean_llm_output(raw_content)
                    return content

                except PermissionError:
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

        raise RuntimeError(f"All candidate models failed. Last error: {last_error}")
