import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

from agent_tools import TOOLS
from schemas import DiscountAnswer


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    user_message = (
        " ".join(sys.argv[1:])
        or "A jacket costs 120 dollars and has a 25 percent discount. What is the final price?"
    )

    agent = create_agent(
        model=model,
        tools=TOOLS,
        response_format=ToolStrategy(DiscountAnswer),
        system_prompt=(
            "You are a pricing assistant. Use tools for discount calculations. "
            "Return the final answer using the requested structured schema."
        ),
    )

    print(f"Model: {model}")
    print(f"User: {user_message}\n")

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]}
    )

    structured_response = result["structured_response"]

    print("Structured output:")
    print(structured_response.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
