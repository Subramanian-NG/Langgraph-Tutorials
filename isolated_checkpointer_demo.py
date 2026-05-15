import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from agent_tools import TOOLS


def create_memory_agent(model: str, name: str, checkpointer: InMemorySaver):
    return create_agent(
        model=model,
        tools=TOOLS,
        checkpointer=checkpointer,
        system_prompt=(
            f"You are {name}, a concise assistant. Use only the conversation "
            "history available in your own checkpointer thread."
        ),
    )


def print_agent_response(agent_name: str, result: dict) -> None:
    final_message = result["messages"][-1]
    print(f"{agent_name}: {final_message.content}\n")


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    thread_id = "ticket_1234"
    config = {"configurable": {"thread_id": thread_id}}

    agent1 = create_memory_agent(model, "Agent 1", InMemorySaver())
    agent2 = create_memory_agent(model, "Agent 2", InMemorySaver())

    print(f"Model: {model}")
    print(f"Thread ID: {thread_id}")
    print("Both agents use the same thread_id but different InMemorySaver instances.\n")

    first_message = (
        "This ticket was created by Adam, assigned to Priya, "
        "and opened because the customer cannot reset their password."
    )
    print(f"User to Agent 1: {first_message}")
    result = agent1.invoke(
        {"messages": [{"role": "user", "content": first_message}]},
        config=config,
    )
    print_agent_response("Agent 1", result)

    second_message = "Who created this ticket, and who is assigned to it?"
    print(f"User to Agent 2: {second_message}")
    result = agent2.invoke(
        {"messages": [{"role": "user", "content": second_message}]},
        config=config,
    )
    print_agent_response("Agent 2", result)

    print(
        "If Agent 2 does not know, that proves thread_id alone is not enough. "
        "The checkpointer storage must also be shared."
    )


if __name__ == "__main__":
    main()
