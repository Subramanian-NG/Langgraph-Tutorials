import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent

from agent_tools import TOOLS


def print_message(message) -> None:
    message_type = message.__class__.__name__

    if getattr(message, "tool_calls", None):
        print(f"{message_type}: requested tool call(s)")
        for tool_call in message.tool_calls:
            print(f"  - {tool_call['name']}({tool_call['args']})")
        return

    tool_name = getattr(message, "name", None)
    if tool_name:
        print(f"{message_type} from {tool_name}: {message.content}")
        return

    if message.content:
        print(f"{message_type}: {message.content}")


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")

    agent = create_agent(
        model=model,
        tools=TOOLS,
        system_prompt=(
            "You are a concise assistant. Use tools when they provide information "
            "you do not know directly. For arithmetic, use the math tools instead "
            "of doing the calculation yourself."
        ),
    )

    user_message = (
        " ".join(sys.argv[1:])
        or "What is 10 plus 5, then multiply the result by 3?"
    )

    print(f"Model: {model}")
    print(f"User: {user_message}\n")
    print("Streaming agent updates:\n")

    for update in agent.stream(
        {"messages": [{"role": "user", "content": user_message}]},
        stream_mode="updates",
    ):
        for node_name, node_update in update.items():
            print(f"[{node_name}]")
            for message in node_update.get("messages", []):
                print_message(message)
            print()


if __name__ == "__main__":
    main()
