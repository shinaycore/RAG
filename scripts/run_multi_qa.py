import asyncio
from src.chat_engine import ChatEngine
from config.logger import get_logger

log = get_logger(__name__)

async def test_multiple_queries():
    engine = ChatEngine()
    
    questions = [
        "What is the Transformer model architecture and how does it use self-attention?",
        "How does BERT pre-training work using Masked Language Modeling (MLM)?",
        "What is few-shot learning as described in the GPT-3 paper?",
    ]
    
    for q in questions:
        print("\n" + "="*70)
        print(f"QUESTION: {q}")
        print("="*70)
        
        response = await engine.query(
            user_query=q,
            session_id="multi_qa_test",
            top_k=5,
            similarity_threshold=0.45,
        )
        
        print("ANSWER:")
        print(response.answer)
        print("\nSOURCES:")
        for s in response.sources:
            print(f"  • {s.source} (Page {s.page_number}) - Score: {s.score}")

if __name__ == "__main__":
    asyncio.run(test_multiple_queries())

