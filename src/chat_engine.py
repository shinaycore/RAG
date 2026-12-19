import asyncio
from dataclasses import dataclass
from typing import Any

from config.logger import get_logger
from src.config import get_settings
from src.embedding import Embedder
from src.llm_client import LLMClient
from src.prompt_builder import PromptBuilder
from src.vector_store import VectorStore

log = get_logger(__name__)


@dataclass(slots=True)
class CitationSource:
    source: str
    page_number: int
    page_end: int
    score: float | None
    text_preview: str


@dataclass(slots=True)
class ChatResponse:
    answer: str
    sources: list[CitationSource]
    session_id: str
    model_used: str


class SessionManager:
    """
    In-memory session manager that retains multi-turn conversational history.
    """

    def __init__(self, max_turns: int = 5):
        self._sessions: dict[str, list[dict[str, str]]] = {}
        self.max_turns = max_turns

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        """Returns the recent conversation history for a given session."""
        history = self._sessions.get(session_id, [])
        # Each turn is 2 messages (user + assistant)
        max_messages = self.max_turns * 2
        return history[-max_messages:]

    def add_turn(self, session_id: str, user_message: str, assistant_message: str) -> None:
        """Appends a user/assistant interaction to the session history."""
        if session_id not in self._sessions:
            self._sessions[session_id] = []
        self._sessions[session_id].append({"role": "user", "content": user_message})
        self._sessions[session_id].append({"role": "assistant", "content": assistant_message})

    def clear_session(self, session_id: str) -> None:
        """Resets the conversation history for a session."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            log.info(f"Cleared session history for: {session_id}")


def interleave(result_lists: list[list[dict[str, Any]]], limit: int) -> list[dict[str, Any]]:
    """Takes results from each list in turn (1st of each, then 2nd of each, ...), skipping repeats."""
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []
    for rank in range(max((len(r) for r in result_lists), default=0)):
        for results in result_lists:
            if rank < len(results) and results[rank]["chunk_id"] not in seen:
                seen.add(results[rank]["chunk_id"])
                merged.append(results[rank])
    return merged[:limit]


class ChatEngine:
    """
    Coordinates the full Conversational RAG loop:
    1. Query Embedding
    2. ChromaDB Semantic Retrieval & Filtering
    3. Session History Integration
    4. Prompt & Citation Assembly
    5. OpenRouter LLM Synthesis
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        llm_client: LLMClient | None = None,
        prompt_builder: PromptBuilder | None = None,
        session_manager: SessionManager | None = None,
    ):
        self.embedder = embedder or Embedder()
        self.vector_store = vector_store or VectorStore()
        self.llm_client = llm_client or LLMClient()
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.session_manager = session_manager or SessionManager()

        log.info("ChatEngine initialized successfully")

    async def query(
        self,
        user_query: str,
        session_id: str = "default",
        api_key: str | None = None,
        model: str | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        filter_source: str | None = None,
        vector_store: VectorStore | None = None,
    ) -> ChatResponse:
        """
        Processes a user question, retrieves relevant context chunks, and generates a grounded response.
        """
        log.info(f"Processing query: '{user_query}' for session '{session_id}'")

        store = vector_store or self.vector_store
        settings = get_settings()
        top_k = top_k or settings.top_k
        if similarity_threshold is None:
            similarity_threshold = settings.similarity_threshold

        history = self.session_manager.get_history(session_id)

        # 1. Embed the query. A follow-up like "and the decoder?" means little on
        #    its own, so it is also searched together with the previous question.
        #    Embedding and search are blocking calls, so they run in a worker
        #    thread to keep the event loop free for other requests.
        queries = [user_query]
        previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), None)
        if previous and settings.use_previous_question:
            queries.append(f"{previous} {user_query}")
        embeddings = await asyncio.to_thread(self.embedder.embed_queries, queries)

        # 2. Retrieve top-k chunks for each query and alternate between them.
        result_lists = [
            await asyncio.to_thread(
                store.search,
                query_embedding=embedding,
                n_results=top_k,
                filter_source=filter_source,
            )
            for embedding in embeddings
        ]
        raw_results = interleave(result_lists, top_k)

        # 3. Filter by similarity threshold
        relevant_chunks: list[dict[str, Any]] = []
        for res in raw_results:
            score = res.get("score")
            if score is None or score >= similarity_threshold:
                relevant_chunks.append(res)

        log.info(f"Retrieved {len(relevant_chunks)} relevant chunk(s) (threshold >= {similarity_threshold})")

        # 5. Assemble messages with context and history
        messages = self.prompt_builder.build_messages(
            query=user_query,
            retrieved_chunks=relevant_chunks,
            chat_history=history,
        )

        # 6. Generate answer via OpenRouter LLM
        active_model = model or self.llm_client.default_model
        answer = await self.llm_client.generate_response(
            messages=messages,
            api_key=api_key,
            model=active_model,
        )

        # 7. Record turn in conversational memory
        self.session_manager.add_turn(
            session_id=session_id,
            user_message=user_query,
            assistant_message=answer,
        )

        # 8. Build structured citation sources
        citation_sources = [
            CitationSource(
                source=chunk["source"],
                page_number=chunk["page_number"],
                page_end=chunk.get("page_end", chunk["page_number"]),
                score=round(chunk["score"], 4) if chunk.get("score") is not None else None,
                text_preview=chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"],
            )
            for chunk in relevant_chunks
        ]

        return ChatResponse(
            answer=answer,
            sources=citation_sources,
            session_id=session_id,
            model_used=active_model,
        )
