import os
import asyncio
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt

from src.chat_engine import ChatEngine
from config.logger import get_logger

load_dotenv()
log = get_logger(__name__)
console = Console()


async def main():
    console.print(
        Panel.fit(
            "[bold cyan]Multi-PDF Conversational RAG Chatbot[/bold cyan]\n"
            "[dim]Powered by ChromaDB, Sentence-Transformers & OpenRouter (BYOK)[/dim]",
            border_style="cyan",
        )
    )

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        console.print("[yellow]Notice: No OPENROUTER_API_KEY found in .env file.[/yellow]")
        api_key = Prompt.ask("[bold green]Enter your OpenRouter API Key (sk-or-v1-...)[/bold green]", password=True)
        if not api_key:
            console.print("[red]API Key is required to chat with the LLM. Exiting.[/red]")
            return

    model = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
    engine = ChatEngine()

    stats = engine.vector_store.get_stats()
    indexed_docs = engine.vector_store.get_indexed_sources()

    console.print(f"\n[bold]Indexed Documents in Vector Store ({stats['total_chunks']} total chunks):[/bold]")
    for doc in indexed_docs:
        count = stats["documents"].get(doc, 0)
        console.print(f"  • [cyan]{doc}[/cyan] ({count} chunks)")

    console.print("\n[dim]Commands: [bold]/reset[/bold] (clear chat memory) | [bold]/exit[/bold] (quit)[/dim]\n")

    session_id = "cli_session"

    while True:
        try:
            user_input = Prompt.ask("[bold blue]You[/bold blue]").strip()
            if not user_input:
                continue

            if user_input.lower() in ("/exit", "/quit", "exit", "quit"):
                console.print("[green]Goodbye![/green]")
                break

            if user_input.lower() == "/reset":
                engine.session_manager.clear_session(session_id)
                console.print("[yellow]Conversational memory cleared for this session.[/yellow]\n")
                continue

            with console.status("[bold green]Searching documents & generating answer...[/bold green]", spinner="dots"):
                response = await engine.query(
                    user_query=user_input,
                    session_id=session_id,
                    api_key=api_key,
                    model=model,
                    top_k=6,
                    similarity_threshold=0.35,
                )

            # Render Answer
            console.print("\n[bold purple]Assistant[/bold purple]:")
            console.print(Markdown(response.answer))

            # Render Sources
            if response.sources:
                console.print("\n[dim]Source Citations:[/dim]")
                for src in response.sources:
                    score_pct = f"{src.score * 100:.1f}%" if src.score else "N/A"
                    console.print(
                        f"  [dim]• [bold]{src.source}[/bold] (Page {src.page_number}) - Match: {score_pct}[/dim]"
                    )
            console.print("\n" + "─" * 60 + "\n")

        except KeyboardInterrupt:
            console.print("\n[green]Session ended.[/green]")
            break
        except Exception as e:
            console.print(f"\n[red]Error:[/red] {e}\n")


if __name__ == "__main__":
    asyncio.run(main())

