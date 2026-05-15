import os
import sys
from typing import TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langgraph.graph import END, START, StateGraph

from agent_tools import calculate_discount
from rag_agent import search_support_policies


class MultiAgentState(TypedDict):
    user_message: str
    policy_findings: str
    refund_math: str
    final_answer: str


def final_message_content(result: dict) -> str:
    return result["messages"][-1].content


def create_policy_agent(model: str):
    return create_agent(
        model=model,
        tools=[search_support_policies],
        system_prompt=(
            "You are a support policy specialist. Retrieve relevant support "
            "policy documents and summarize only the policy guidance needed "
            "for the user's case. Mention policy ids."
        ),
    )


def create_refund_math_agent(model: str):
    return create_agent(
        model=model,
        tools=[calculate_discount],
        system_prompt=(
            "You are a refund math specialist. Use tools for discount and "
            "refund baseline calculations. Return the calculation clearly."
        ),
    )


def create_coordinator_agent(model: str):
    return create_agent(
        model=model,
        tools=[],
        system_prompt=(
            "You are the coordinator. Combine the policy specialist findings "
            "and refund math specialist findings into one concise final answer. "
            "Do not invent policy. If information is missing, say what is missing."
        ),
    )


def build_graph(model: str):
    policy_agent = create_policy_agent(model)
    refund_math_agent = create_refund_math_agent(model)
    coordinator_agent = create_coordinator_agent(model)

    def policy_node(state: MultiAgentState) -> dict:
        result = policy_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": state["user_message"],
                    }
                ]
            }
        )
        return {"policy_findings": final_message_content(result)}

    def refund_math_node(state: MultiAgentState) -> dict:
        result = refund_math_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": state["user_message"],
                    }
                ]
            }
        )
        return {"refund_math": final_message_content(result)}

    def coordinator_node(state: MultiAgentState) -> dict:
        result = coordinator_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Original user request:\n"
                            f"{state['user_message']}\n\n"
                            "Policy specialist findings:\n"
                            f"{state['policy_findings']}\n\n"
                            "Refund math specialist findings:\n"
                            f"{state['refund_math']}\n\n"
                            "Give the final support recommendation."
                        ),
                    }
                ]
            }
        )
        return {"final_answer": final_message_content(result)}

    graph_builder = StateGraph(MultiAgentState)
    graph_builder.add_node("policy_agent", policy_node)
    graph_builder.add_node("refund_math_agent", refund_math_node)
    graph_builder.add_node("coordinator_agent", coordinator_node)

    graph_builder.add_edge(START, "policy_agent")
    graph_builder.add_edge("policy_agent", "refund_math_agent")
    graph_builder.add_edge("refund_math_agent", "coordinator_agent")
    graph_builder.add_edge("coordinator_agent", END)

    return graph_builder.compile()


def main() -> None:
    load_dotenv()

    if "GOOGLE_API_KEY" not in os.environ:
        print("Missing GOOGLE_API_KEY.")
        print('Add it to .env with: GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    model = os.environ.get("LANGCHAIN_MODEL", "google_genai:gemini-3.1-flash-lite-preview")
    user_message = (
        " ".join(sys.argv[1:])
        or (
            "A customer bought a monitor for $320 with a 15 percent discount. "
            "The replacement arrived damaged. What should support recommend?"
        )
    )

    graph = build_graph(model)

    print(f"Model: {model}")
    print("LangGraph multi-agent demo")
    print(f"User: {user_message}")
    print()

    final_state = graph.invoke({"user_message": user_message})

    print("Policy specialist:")
    print(final_state["policy_findings"])
    print()
    print("Refund math specialist:")
    print(final_state["refund_math"])
    print()
    print("Coordinator final answer:")
    print(final_state["final_answer"])


if __name__ == "__main__":
    main()
