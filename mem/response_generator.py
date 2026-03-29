from typing import Dict, List
import dspy
import asyncio
from rich.console import Console
from rich.rule import Rule

import warnings

warnings.filterwarnings("ignore")

from mem.generate_embeddings import generate_embeddings
from mem.chat_history import load_transcript, save_transcript
from mem.summarizer import compact_transcript
from mem.vectordb import search_memories, stringify_retrieved_point

console = Console(log_path=False)
dspy.configure_cache(
    enable_disk_cache=False,
    enable_memory_cache=False,
)


model = dspy.LM(
    model="gpt-5-mini", reasoning_effort="minimal", temperature=1, max_tokens=16000
)


class ResponseGenerator(dspy.Signature):
    """
    You will be given a past conversation transcript between user and an AI agent. Also the latest question by the user.

    You have the option to look up the past memories from a vector database to fetch relevant context if required. If you can't find the answer to user's question from transcript or from your own internal knowledge, use the provided search tool calls to search for information.

    Just answer the user's question directly. Do not comment on what is or isn't in memory. Do not tell the user about knowledge gaps, missing memories, or what needs to be saved. Memory management happens separately and is not your concern.
    """

    transcript: list[dict] = dspy.InputField()
    question: str = dspy.InputField()
    response: str = dspy.OutputField()


async def run_chat(user_id):

    async def fetch_similar_memories(search_text: str):
        """
        Search memories from vector database if conversation requires additional context.

        Args:
        - search_text : The string to embed and do vector similarity search
        """

        console.log("Search text: ", search_text)

        search_vector = (await generate_embeddings([search_text]))[0]
        memories = await search_memories(
            search_vector,
            user_id=user_id,
        )
        memories_str = [stringify_retrieved_point(m_) for m_ in memories]
        console.log(f"Retrieved memories: \n", "\n- ".join(memories_str))
        return {"memories": memories_str}

    response_generator = dspy.ReAct(
        ResponseGenerator, tools=[fetch_similar_memories], max_iters=2
    )
    past_messages = await load_transcript(user_id)

    console.print("Let's begin to chat!", style="bold green")

    while True:
        question = console.input("[bold cyan]> [/bold cyan]")
        console.print(Rule(style="grey50"))

        with console.status("[bold green] Working..."):

            with dspy.context(lm=model):
                out = await response_generator.acall(
                    transcript=past_messages,
                    question=question,
                )

            response = out.response

            past_messages.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": response},
                ]
            )

            past_messages = await compact_transcript(user_id, past_messages)
            await save_transcript(user_id, past_messages)

        console.print(f"\nAI: {response}\n\n", style="bold green")
