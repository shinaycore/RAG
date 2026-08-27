import asyncio
import httpx

async def get_free_models():
    async with httpx.AsyncClient() as client:
        r = await client.get("https://openrouter.ai/api/v1/models")
        data = r.json()
        models = data.get("data", [])
        free_models = []
        for m in models:
            m_id = m.get("id", "")
            pricing = m.get("pricing", {})
            prompt_price = float(pricing.get("prompt", 1.0))
            if ":free" in m_id or prompt_price == 0.0:
                free_models.append(m_id)
        
        print(f"Found {len(free_models)} free models:")
        for fm in sorted(free_models)[:25]:
            print(f"  - {fm}")

if __name__ == "__main__":
    asyncio.run(get_free_models())

