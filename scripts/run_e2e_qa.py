import asyncio
from src.chat_engine import ChatEngine
from config.logger import get_logger

log = get_logger(__name__)

async def test_e2e():
    engine = ChatEngine()
    
    question = "What is the Transformer model architecture and how does multi-head attention work?"
    log.info(f"Question: {question}")
    
    response = await engine.query(
        user_query=question,
        session_id="test_e2e_session",
        top_k=6,
        similarity_threshold=0.35,
    )
    
    print("\n" + "="*50)
    print("ANSWER:")
    print(response.answer)
    print("="*50)
    print("SOURCES:")
    for s in response.sources:
        print(f"  - {s.source} (Page {s.page_number}) [Score: {s.score}]")
    print("="*50)

if __name__ == "__main__":
    asyncio.run(test_e2e())

