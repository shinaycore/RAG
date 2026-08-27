import asyncio
from unittest.mock import AsyncMock, patch

from src.models import Chunk
from src.prompt_builder import PromptBuilder
from src.chat_engine import ChatEngine, SessionManager


def test_prompt_builder():
    builder = PromptBuilder()
    mock_chunks = [
        {
            "chunk_id": "c1",
            "text": "The Transformer uses multi-head attention.",
            "source": "self_attention.pdf",
            "page_number": 3,
            "score": 0.92,
        }
    ]
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    messages = builder.build_messages("What does it use?", mock_chunks, history)

    assert len(messages) == 4
    assert messages[0]["role"] == "system"
    assert "self_attention.pdf" in messages[0]["content"]
    assert "Page 3" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "Hi"}
    assert messages[2] == {"role": "assistant", "content": "Hello!"}
    assert messages[3] == {"role": "user", "content": "What does it use?"}


def test_session_manager():
    sm = SessionManager(max_turns=2)
    sm.add_turn("s1", "Q1", "A1")
    sm.add_turn("s1", "Q2", "A2")
    sm.add_turn("s1", "Q3", "A3")

    history = sm.get_history("s1")
    # max_turns=2 -> 4 messages (Q2, A2, Q3, A3)
    assert len(history) == 4
    assert history[0]["content"] == "Q2"
    assert history[-1]["content"] == "A3"

    sm.clear_session("s1")
    assert len(sm.get_history("s1")) == 0


async def test_chat_engine_mock():
    engine = ChatEngine()
    engine.llm_client.generate_response = AsyncMock(
        return_value="Multi-head attention allows the model to attend to information from different representation subspaces [Document: self_attention.pdf, Page 3]."
    )

    response = await engine.query(
        user_query="What is multi-head attention?",
        session_id="test_session",
        api_key="mock_key",
    )

    assert response.answer is not None
    assert len(response.sources) > 0
    assert response.session_id == "test_session"
    assert "self_attention.pdf" in [s.source for s in response.sources]

    # Verify session memory recorded the turn
    history = engine.session_manager.get_history("test_session")
    assert len(history) == 2
    assert history[0]["content"] == "What is multi-head attention?"


def run_tests():
    test_prompt_builder()
    print("✓ test_prompt_builder passed")
    test_session_manager()
    print("✓ test_session_manager passed")
    asyncio.run(test_chat_engine_mock())
    print("✓ test_chat_engine_mock passed")
    print("\nAll Step 2 unit and integration tests passed successfully!")


if __name__ == "__main__":
    run_tests()

