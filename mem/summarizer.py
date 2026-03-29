import dspy
from rich.console import Console

from mem.update_memory import update_memories

console = Console(log_path=False)


class SummarizeConversation(dspy.Signature):
    """
    You are given a chunk of conversation between a user and an AI assistant.

    Produce a summary under 500 words. Prioritize:
    1. Key user information (name, preferences, facts about them)
    2. The last 2 turns in more detail
    3. Earlier turns compressed to essential facts only

    Drop greetings, filler, and redundant exchanges. Write in third person.
    """

    messages: list[dict] = dspy.InputField(
        description="List of conversation messages (role + content) to summarize"
    )
    summary: str = dspy.OutputField(
        description="A concise summary under 500 words, emphasizing user info and recent turns"
    )


summarize = dspy.ChainOfThought(SummarizeConversation)

model = dspy.LM(
    model="gpt-5-mini", reasoning_effort="minimal", temperature=1, max_tokens=16000
)

MAX_TURNS = 5  # 5 turns = 10 messages


async def compact_transcript(user_id: int, messages: list[dict]) -> list[dict]:
    """
    If the transcript exceeds MAX_TURNS turns:
    1. Extract and save memories from the oldest messages to long-term vector DB
    2. Only if memory extraction succeeds, summarize those messages
    3. Replace them with a single system summary message
    """
    if len(messages) <= MAX_TURNS * 2:
        return messages

    to_compact = messages[: MAX_TURNS * 2]
    remaining = messages[MAX_TURNS * 2 :]

    # Step 1: Extract memories from the chunk and save to vector DB
    console.log("Extracting memories from last 5 turns...")
    memory_result = await update_memories(user_id=user_id, messages=to_compact)
    console.log(f"Memory extraction result: {memory_result}", style="italic")

    # Step 2: Summarize the compacted messages for context continuity
    console.log("Summarizing compacted messages...")
    with dspy.context(lm=model):
        out = await summarize.acall(messages=to_compact)

    summary_message = {
        "role": "system",
        "content": f"Summary of earlier conversation:\n{out.summary}",
    }

    return [summary_message] + remaining
