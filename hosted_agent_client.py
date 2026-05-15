import os
import sys

from dotenv import load_dotenv
from langgraph_sdk import get_sync_client


DEFAULT_DEPLOYMENT_URL = "http://127.0.0.1:2024"
ASSISTANT_ID = "support_agent"


def main() -> None:
    load_dotenv()

    deployment_url = os.environ.get("LANGGRAPH_DEPLOYMENT_URL", DEFAULT_DEPLOYMENT_URL)
    user_message = (
        " ".join(sys.argv[1:])
        or "A customer paid 320 dollars with a 15 percent discount. What is the refund baseline?"
    )

    client = get_sync_client(url=deployment_url)

    thread = client.threads.create()
    thread_id = thread["thread_id"]

    print(f"Deployment URL: {deployment_url}")
    print(f"Assistant ID: {ASSISTANT_ID}")
    print(f"Thread ID: {thread_id}")
    print(f"User: {user_message}")
    print()

    result = client.runs.wait(
        thread_id,
        ASSISTANT_ID,
        input={"messages": [{"role": "user", "content": user_message}]},
    )

    print("Hosted agent output:")
    print(result["messages"][-1]["content"])


if __name__ == "__main__":
    main()
