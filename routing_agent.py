import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

from agent_tools import (
    TOOLS,
    add_numbers,
    calculate_discount,
    get_current_time,
    multiply_numbers,
)
from schemas import DiscountAnswer


TIME_KEYWORDS = {"time", "date", "today", "now"}
MATH_KEYWORDS = {"add", "plus", "sum", "multiply", "multiplied", "times", "product"}
DISCOUNT_KEYWORDS = {"discount", "percent off", "% off", "sale price", "final price"}


def detect_routes(user_message: str) -> list[str]:
    text = user_message.lower()
    routes = []

    if any(keyword in text for keyword in TIME_KEYWORDS):
        routes.append("time")

    if any(keyword in text for keyword in DISCOUNT_KEYWORDS):
        routes.append("discount")

    if any(keyword in text for keyword in MATH_KEYWORDS):
        routes.append("math")

    return routes


def create_basic_agent(model: str, route: str):
    route_tools = {
        "time": [get_current_time],
        "math": [add_numbers, multiply_numbers],
        "general": TOOLS,
    }[route]

    return create_agent(
        model=model,
        tools=route_tools,
        system_prompt=(
            "You are a concise assistant. Use the available tools when they are "
            "relevant. If the request does not match the available tools, answer "
            "directly."
        ),
    )


def create_discount_agent(model: str):
    return create_agent(
        model=model,
        tools=[calculate_discount],
        response_format=ToolStrategy(DiscountAnswer),
        system_prompt=(
            "You are a pricing assistant. Use the discount tool for discount "
            "calculations. Return the final answer using the requested structured "
            "schema."
        ),
    )


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    user_message = " ".join(sys.argv[1:]) or "What time is it now?"
    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    routes = detect_routes(user_message)

    if len(routes) > 1:
        print(f"Multiple possible routes: {', '.join(routes)}")
        print("Please ask one question at a time or clarify which task you want.")
        return

    route = routes[0] if routes else "general"

    print(f"Model: {model}")
    print(f"Route: {route}")
    print(f"User: {user_message}\n")

    if route == "discount":
        agent = create_discount_agent(model)
    else:
        agent = create_basic_agent(model, route)

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]}
    )

    if route == "discount":
        structured_response = result["structured_response"]
        print("Structured output:")
        print(structured_response.model_dump_json(indent=2))
        return

    final_message = result["messages"][-1]
    print("Agent output:")
    print(final_message.content)


if __name__ == "__main__":
    main()
