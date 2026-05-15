import os
import sys
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore


@dataclass
class SupportContext:
    user_id: str


@tool
def save_user_preference(
    preference_key: str,
    preference_value: str,
    runtime: ToolRuntime[SupportContext],
) -> str:
    """Save a long-term preference for the current support user."""
    namespace = (runtime.context.user_id, "preferences")
    runtime.store.put(namespace, preference_key, {"value": preference_value})
    return f"Saved {preference_key}={preference_value} for {runtime.context.user_id}."


@tool
def get_user_preference(
    preference_key: str,
    runtime: ToolRuntime[SupportContext],
) -> str:
    """Read a long-term preference for the current support user."""
    namespace = (runtime.context.user_id, "preferences")
    item = runtime.store.get(namespace, preference_key)

    if item is None:
        return f"No saved preference found for {preference_key}."

    return f"{preference_key}={item.value['value']}"


def print_turn(title: str, result: dict) -> None:
    print(title)
    print(result["messages"][-1].content)
    print()


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    checkpointer = InMemorySaver()
    store = InMemoryStore()

    agent = create_agent(
        model=model,
        tools=[save_user_preference, get_user_preference],
        context_schema=SupportContext,
        checkpointer=checkpointer,
        store=store,
        system_prompt=(
            "You are a support assistant. Use save_user_preference when the user "
            "asks you to remember a stable preference. Use get_user_preference "
            "when the user asks about a saved preference. For questions about "
            "what happened earlier in this ticket thread, answer from the "
            "conversation history."
        ),
    )

    context = SupportContext(user_id="support_user_42")
    ticket_1234_config = {"configurable": {"thread_id": "ticket_1234"}}
    ticket_5678_config = {"configurable": {"thread_id": "ticket_5678"}}

    print(f"Model: {model}")
    print("Same agent, same user, same store, two different thread_ids.")
    print()

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Remember that my ticket_summary_style preference is concise."
                    ),
                }
            ]
        },
        config=ticket_1234_config,
        context=context,
    )
    print_turn("Thread ticket_1234 writes to store:", result)

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What is my ticket_summary_style preference?",
                }
            ]
        },
        config=ticket_5678_config,
        context=context,
    )
    print_turn("Thread ticket_5678 reads from store:", result)

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What did I ask earlier in this ticket thread?",
                }
            ]
        },
        config=ticket_5678_config,
        context=context,
    )
    print_turn("Thread ticket_5678 reads its own checkpoint state:", result)

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What did I ask earlier in this ticket thread?",
                }
            ]
        },
        config=ticket_1234_config,
        context=context,
    )
    print_turn("Thread ticket_1234 reads its own checkpoint state:", result)

    print("store.put(namespace, key, value) in this script:")
    print('namespace = ("support_user_42", "preferences")')
    print('key       = "ticket_summary_style"')
    print('value     = {"value": "concise"}')


if __name__ == "__main__":
    main()
