import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from agent_tools import TOOLS


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    thread_id = os.environ.get("LANGGRAPH_THREAD_ID", "local-learning-thread")
    config = {"configurable": {"thread_id": thread_id}}

    agent = create_agent(
        model=model,
        tools=TOOLS,
        checkpointer=InMemorySaver(),
        system_prompt=(
            "You are a concise assistant. Use tools when they provide information "
            "you do not know directly. Use the conversation history to understand "
            "follow-up requests."
        ),
    )

    print(f"Model: {model}")
    print(f"Thread ID: {thread_id}")
    print('Type "exit" to stop.\n')

    while True:
        user_message = input("You: ").strip()

        if user_message.lower() in {"exit", "quit"}:
            break

        if not user_message:
            continue

        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_message}]},
            config=config,
        )

        final_message = result["messages"][-1]
        print(f"Agent: {final_message.content}\n")


if __name__ == "__main__":
    main()
