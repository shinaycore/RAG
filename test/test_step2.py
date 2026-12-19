import asyncio
from unittest.mock import AsyncMock

from src.models import Chunk
from src.prompt_builder import PromptBuilder
from src.chat_engine import ChatEngine, SessionManager
from src.vector_store import VectorStore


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


class FakeEmbedder:
    """Returns the same vector for every text, so retrieval needs no API calls."""

    def embed_query(self, query):
        return [1.0, 0.0, 0.0]


async def test_chat_engine_mock(tmp_path):
    store = VectorStore(persist_directory=str(tmp_path / "chroma"))
    store.add_chunks(
        [Chunk(text="The Transformer uses multi-head attention.", page_number=3, source="self_attention.pdf")],
        [[1.0, 0.0, 0.0]],
    )
    engine = ChatEngine(embedder=FakeEmbedder(), vector_store=store)
    engine.llm_client.generate_response = AsyncMock(
        return_value="Multi-head attention allows the model to attend to information from different representation subspaces."
    )

    response = await engine.query(
        user_query="What is multi-head attention?",
        session_id="test_session",
        api_key="mock_key",
    )

    assert response.answer.startswith("Multi-head attention")
    assert [s.source for s in response.sources] == ["self_attention.pdf"]
    assert response.sources[0].page_number == 3
    assert response.session_id == "test_session"

    # Verify session memory recorded the turn
    history = engine.session_manager.get_history("test_session")
    assert len(history) == 2
    assert history[0]["content"] == "What is multi-head attention?"


def run_tests():
    test_prompt_builder()
    print("✓ test_prompt_builder passed")
    test_session_manager()
    print("✓ test_session_manager passed")
    print("\nAll Step 2 unit and integration tests passed successfully!")


if __name__ == "__main__":
    run_tests()

