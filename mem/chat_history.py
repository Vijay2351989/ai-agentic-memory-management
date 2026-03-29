import json
import os
import redis.asyncio as redis

redis_client = redis.Redis(
    host=os.environ.get("REDIS_HOST", "localhost"),
    port=int(os.environ.get("REDIS_PORT", 6379)),
    username=os.environ.get("REDIS_USERNAME"),
    password=os.environ.get("REDIS_PASSWORD"),
    decode_responses=True,
)

COLLECTION = "memories"


def _key(user_id: int) -> str:
    return f"{COLLECTION}:{user_id}:transcript"


async def load_transcript(user_id: int) -> list[dict]:
    data = await redis_client.get(_key(user_id))
    if data is None:
        return []
    return json.loads(data)


TRANSCRIPT_TTL = 5 * 60 * 60  # 5 hours in seconds


async def save_transcript(user_id: int, messages: list[dict]):
    await redis_client.set(_key(user_id), json.dumps(messages), ex=TRANSCRIPT_TTL)
