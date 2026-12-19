"""OpenRouter client: fallbacks, errors, and cleaning of model output."""

import httpx
import pytest
import respx

from src.errors import InvalidAPIKeyError, LLMUnavailableError, MissingAPIKeyError
from src.llm_client import FALLBACK_FREE_MODELS, OPENROUTER_API_URL, LLMClient, clean_llm_output

MESSAGES = [{"role": "user", "content": "hi"}]


def answer(text):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def requested_models(route):
    import json

    return [json.loads(call.request.read())["model"] for call in route.calls]


@pytest.fixture
def client():
    return LLMClient(default_api_key="", default_model="free/default:free", timeout=5)


async def test_missing_key_raises_before_any_request(client):
    with respx.mock:
        route = respx.post(OPENROUTER_API_URL)
        with pytest.raises(MissingAPIKeyError):
            await client.generate_response(MESSAGES)
        assert not route.called


@respx.mock
async def test_returns_the_first_models_answer(client):
    route = respx.post(OPENROUTER_API_URL).mock(return_value=answer("Hello"))
    assert await client.generate_response(MESSAGES, api_key="k") == "Hello"
    assert requested_models(route) == ["free/default:free"]
    sent = route.calls.last.request
    assert sent.headers["Authorization"] == "Bearer k"


@respx.mock
async def test_falls_back_through_free_models_on_errors(client):
    route = respx.post(OPENROUTER_API_URL).mock(
        side_effect=[
            httpx.Response(200, json={"error": {"message": "overloaded"}}),
            httpx.Response(200, json={"choices": []}),
            httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
            answer("Finally"),
        ]
    )
    assert await client.generate_response(MESSAGES, api_key="k") == "Finally"
    assert requested_models(route) == ["free/default:free", *FALLBACK_FREE_MODELS]


@respx.mock
async def test_timeouts_fall_back_too(client):
    route = respx.post(OPENROUTER_API_URL).mock(side_effect=[httpx.ReadTimeout("slow"), answer("ok")])
    assert await client.generate_response(MESSAGES, api_key="k") == "ok"
    assert route.call_count == 2


@respx.mock
async def test_all_models_failing_raises(client):
    respx.post(OPENROUTER_API_URL).mock(return_value=httpx.Response(200, json={"error": {"message": "down"}}))
    with pytest.raises(LLMUnavailableError, match="down"):
        await client.generate_response(MESSAGES, api_key="k")


@respx.mock
async def test_invalid_key_stops_immediately(client):
    route = respx.post(OPENROUTER_API_URL).mock(return_value=httpx.Response(401, json={}))
    with pytest.raises(InvalidAPIKeyError):
        await client.generate_response(MESSAGES, api_key="wrong")
    assert route.call_count == 1


@respx.mock
async def test_paid_models_are_only_used_with_the_callers_key():
    server = LLMClient(default_api_key="sk-server", default_model="free/default:free")
    route = respx.post(OPENROUTER_API_URL).mock(return_value=answer("ok"))

    await server.generate_response(MESSAGES, model="paid/model")
    assert requested_models(route)[-1] == "free/default:free"

    await server.generate_response(MESSAGES, model="paid/model", api_key="sk-user")
    assert requested_models(route)[-1] == "paid/model"


def test_empty_key_does_not_fall_back_to_the_environment(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-from-env")
    assert LLMClient(default_api_key="").default_api_key == ""


def test_no_fallback_is_a_paid_model():
    assert all(m.endswith(":free") or m == "openrouter/free" for m in FALLBACK_FREE_MODELS)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>reasoning here</think>The answer.", "The answer."),
        ("Here's a thinking process:\n1. read\n2. think\n---\nThe answer.", "The answer."),
        ("Thinking process: hmm\nDraft: The answer.", "The answer."),
        ("  Plain answer.  ", "Plain answer."),
        ("", ""),
    ],
)
def test_clean_llm_output_removes_reasoning(raw, expected):
    assert clean_llm_output(raw) == expected
