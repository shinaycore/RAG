import asyncio
import os

import httpx
from dotenv import load_dotenv

load_dotenv()


async def test_working_models():
    api_key = os.getenv("OPENROUTER_API_KEY")
    candidates = [
        "openrouter/free",
        "google/gemma-4-31b-it:free",
        "google/gemma-4-26b-a4b-it:free",
        "minimax/minimax-m2.7:free",
        "z-ai/glm-5.2:free",
        "nvidia/nemotron-3.5-lightning:free",
    ]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "Multi-PDF-RAG",
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        for model in candidates:
            print(f"\nTesting: {model}...")
            payload = {
                "model": model,
                "messages": [
                    {"role": "user", "content": "What is the Transformer architecture in 1 sentence?"}
                ],
                "max_tokens": 100,
            }
            try:
                r = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload
                )
                data = r.json()
                if "error" in data:
                    print(f"Error payload: {data['error']}")
                elif "choices" in data and data["choices"]:
                    print(f"✓ Success! Response: {data['choices'][0]['message']['content'].strip()[:150]}...")
                else:
                    print(f"Other response: {data}")
            except Exception as e:
                print(f"Exception: {e}")


if __name__ == "__main__":
    asyncio.run(test_working_models())
