import os
import sys
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from routing_agent import create_basic_agent, create_discount_agent, detect_routes


class RouterState(TypedDict):
    user_message: str
    model: str
    route: str
    answer: str


def router_node(state: RouterState) -> dict:
    routes = detect_routes(state["user_message"])

    if len(routes) > 1:
        return {"route": "clarification"}

    return {"route": routes[0] if routes else "general"}


def route_after_router(
    state: RouterState,
) -> Literal["time_agent", "math_agent", "discount_agent", "general_agent", "clarification"]:
    route_to_node = {
        "time": "time_agent",
        "math": "math_agent",
        "discount": "discount_agent",
        "general": "general_agent",
        "clarification": "clarification",
    }
    return route_to_node[state["route"]]


def time_agent_node(state: RouterState) -> dict:
    return run_basic_agent(state, "time")


def math_agent_node(state: RouterState) -> dict:
    return run_basic_agent(state, "math")


def general_agent_node(state: RouterState) -> dict:
    return run_basic_agent(state, "general")


def discount_agent_node(state: RouterState) -> dict:
    agent = create_discount_agent(state["model"])
    result = agent.invoke(
        {"messages": [{"role": "user", "content": state["user_message"]}]}
    )
    structured_response = result["structured_response"]
    return {"answer": structured_response.model_dump_json(indent=2)}


def clarification_node(state: RouterState) -> dict:
    return {
        "answer": (
            "Multiple possible routes were detected. Please ask one question at "
            "a time or clarify which task you want."
        )
    }


def run_basic_agent(state: RouterState, route: str) -> dict:
    agent = create_basic_agent(state["model"], route)
    result = agent.invoke(
        {"messages": [{"role": "user", "content": state["user_message"]}]}
    )
    final_message = result["messages"][-1]
    return {"answer": final_message.content}


def build_graph():
    graph = StateGraph(RouterState)

    graph.add_node("router", router_node)
    graph.add_node("time_agent", time_agent_node)
    graph.add_node("math_agent", math_agent_node)
    graph.add_node("discount_agent", discount_agent_node)
    graph.add_node("general_agent", general_agent_node)
    graph.add_node("clarification", clarification_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_after_router,
        ["time_agent", "math_agent", "discount_agent", "general_agent", "clarification"],
    )
    graph.add_edge("time_agent", END)
    graph.add_edge("math_agent", END)
    graph.add_edge("discount_agent", END)
    graph.add_edge("general_agent", END)
    graph.add_edge("clarification", END)

    return graph.compile()


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    user_message = " ".join(sys.argv[1:]) or "What time is it now?"
    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    graph = build_graph()

    result = graph.invoke(
        {
            "user_message": user_message,
            "model": model,
            "route": "",
            "answer": "",
        }
    )

    print(f"Model: {model}")
    print(f"Route: {result['route']}")
    print(f"User: {user_message}\n")
    print("Graph output:")
    print(result["answer"])


if __name__ == "__main__":
    main()
