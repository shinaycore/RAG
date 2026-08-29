from typing import Any

SYSTEM_INSTRUCTION_TEMPLATE = """You are an intelligent, precise AI Research Assistant for a Multi-PDF Retrieval-Augmented Generation (RAG) system.

Your goal is to answer the user's questions accurately based ONLY on the provided document excerpts below.

### INSTRUCTIONS:
1. Ground your answers strictly in the provided Context Excerpts.
2. The application displays verified source cards separately. Do NOT include document names, page numbers, bracket citations, or a Sources section in your answer.
3. Keep the answer natural and readable. Use a short direct answer first, then concise bullets when they improve clarity. Use a Markdown table only when the user explicitly asks to compare items.
4. If the provided excerpts do NOT contain enough information to answer the question, state honestly:
   "Based on the currently indexed documents, I do not have enough information to answer this question."
5. Do NOT fabricate facts, cite non-existent pages, or hallucinate beyond what is in the excerpts.
6. Provide clear, structured, and informative explanations in clean Markdown format.

---
### RELEVANT CONTEXT EXCERPTS:
{context_blocks}
---
"""


class PromptBuilder:
    """
    Constructs grounded system prompts and message history for OpenRouter LLM synthesis.
    """

    @staticmethod
    def format_context_blocks(retrieved_chunks: list[dict[str, Any]]) -> str:
        """
        Formats retrieved ChromaDB records into human-readable, numbered context blocks.
        """
        if not retrieved_chunks:
            return "No relevant document excerpts found for this query."

        blocks = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            source = chunk.get("source", "Unknown")
            page = chunk.get("page_number", "?")
            score = chunk.get("score")
            score_str = f" | Relevance: {score:.1%}" if score is not None else ""
            text = chunk.get("text", "").strip()

            block = (
                f"--- [EXCERPT {i}] ---\n"
                f"Source: {source} (Page {page}{score_str})\n"
                f"Content:\n{text}\n"
            )
            blocks.append(block)

        return "\n".join(blocks)

    def build_messages(
        self,
        query: str,
        retrieved_chunks: list[dict[str, Any]],
        chat_history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        """
        Assembles full payload of messages: System Prompt (with context) + History + Current User Query.
        """
        context_str = self.format_context_blocks(retrieved_chunks)
        system_content = SYSTEM_INSTRUCTION_TEMPLATE.format(context_blocks=context_str)

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_content}
        ]

        # Append previous conversation history (excluding previous system prompts)
        if chat_history:
            for msg in chat_history:
                if msg.get("role") in ("user", "assistant"):
                    messages.append({
                        "role": msg["role"],
                        "content": msg["content"]
                    })

        # Append current user question
        messages.append({"role": "user", "content": query})

        return messages
