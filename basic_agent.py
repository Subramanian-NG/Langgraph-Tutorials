import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent

from agent_tools import TOOLS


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

    user_message = " ".join(sys.argv[1:]) or "What time is it now?"

    print(f"Model: {model}")
    print(f"User: {user_message}\n")

    result = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": user_message},
            ]
        }
    )

    final_message = result["messages"][-1]

    print("Agent output:")
    print(final_message.content)


if __name__ == "__main__":
    main()
