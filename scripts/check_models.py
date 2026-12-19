import asyncio
import os

import httpx
from dotenv import load_dotenv

load_dotenv()


async def test_models():
    api_key = os.getenv("OPENROUTER_API_KEY")
    models_to_test = [
        "meta-llama/llama-3.3-70b-instruct:free",
        "google/gemini-2.0-flash-exp:free",
        "deepseek/deepseek-r1:free",
        "mistralai/mistral-7b-instruct:free",
        "qwen/qwen-2.5-72b-instruct:free",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
    ]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "Multi-PDF-RAG",
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        for model in models_to_test:
            print(f"\nTesting model: {model}...")
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": "Say hello in 5 words."}],
                "max_tokens": 50,
            }
            try:
                r = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload
                )
                print(f"Status: {r.status_code}")
                if r.status_code == 200:
                    data = r.json()
                    choices = data.get("choices", [])
                    if choices:
                        print(f"Response: {choices[0]['message']['content'].strip()}")
                    else:
                        print(f"Empty choices! Raw: {data}")
                else:
                    print(f"Error {r.status_code}: {r.text[:200]}")
            except Exception as e:
                print(f"Exception: {e}")


if __name__ == "__main__":
    asyncio.run(test_models())
