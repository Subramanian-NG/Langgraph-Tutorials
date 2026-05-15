import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool

from agent_tools import calculate_discount
from support_policies import POLICY_DOCUMENTS


@tool
def search_support_policies(query: str) -> str:
    """Search support policy documents for refund, discount, damage, or escalation guidance."""
    query_terms = {
        term.strip(".,?!").lower()
        for term in query.split()
        if len(term.strip(".,?!")) >= 4
    }

    scored_documents = []
    for document in POLICY_DOCUMENTS:
        searchable_text = f"{document['title']} {document['content']}".lower()
        score = sum(1 for term in query_terms if term in searchable_text)
        if score:
            scored_documents.append((score, document))

    scored_documents.sort(key=lambda item: item[0], reverse=True)

    if not scored_documents:
        return "No matching support policy documents found."

    results = []
    for score, document in scored_documents[:3]:
        results.append(
            f"[{document['id']}] {document['title']}\n"
            f"Match score: {score}\n"
            f"{document['content']}"
        )

    return "\n\n".join(results)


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
            "The replacement arrived damaged. What refund should support "
            "recommend according to policy?"
        )
    )

    agent = create_agent(
        model=model,
        tools=[search_support_policies, calculate_discount],
        system_prompt=(
            "You are a support policy assistant. For refund, discount, damaged "
            "replacement, or escalation questions, first use search_support_policies. "
            "Use calculate_discount when a discounted refund baseline is needed. "
            "Base your final answer on retrieved policy text and tool results. "
            "Mention the policy document ids you used."
        ),
    )

    print(f"Model: {model}")
    print(f"User: {user_message}")
    print()

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config={
            "run_name": "rag_agent_demo",
            "tags": ["tutorial", "rag", "retrieval"],
        },
    )

    for message in result["messages"]:
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            print(f"Model requested tools: {[tool_call['name'] for tool_call in tool_calls]}")

        if getattr(message, "type", None) == "tool":
            print(f"\nTool result from {message.name}:")
            print(message.content)

    print("\nAgent output:")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
