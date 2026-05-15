import sys

from agent_tools import calculate_discount
from rag_agent import search_support_policies


RETRIEVAL_CASES = [
    {
        "name": "damaged replacement refund",
        "query": "customer refund after damaged replacement",
        "expected_policy_id": "refund-damaged-replacement",
    },
    {
        "name": "discounted order baseline",
        "query": "refund should use discounted price not original price",
        "expected_policy_id": "discount-refund-baseline",
    },
    {
        "name": "high value escalation",
        "query": "refund above 500 dollars needs approval",
        "expected_policy_id": "escalation-high-value",
    },
    {
        "name": "missing damage evidence",
        "query": "damage evidence is missing need photos",
        "expected_policy_id": "missing-evidence",
    },
]


TOOL_CASES = [
    {
        "name": "normal discount",
        "input": {"price": 320, "discount_percent": 15},
        "expected_text": "final price: 272.00",
    },
    {
        "name": "invalid discount too high",
        "input": {"price": 320, "discount_percent": 150},
        "expected_text": "discount_percent must be between 0 and 100",
    },
]


def run_retrieval_evals() -> int:
    failures = 0
    print("Retrieval evals")

    for case in RETRIEVAL_CASES:
        result = search_support_policies.invoke({"query": case["query"]})
        passed = f"[{case['expected_policy_id']}]" in result
        status = "PASS" if passed else "FAIL"
        print(f"{status}: {case['name']}")

        if not passed:
            failures += 1
            print(f"  Expected policy id: {case['expected_policy_id']}")
            print(f"  Result: {result}")

    print()
    return failures


def run_tool_evals() -> int:
    failures = 0
    print("Tool evals")

    for case in TOOL_CASES:
        result = calculate_discount.invoke(case["input"])
        passed = case["expected_text"] in result
        status = "PASS" if passed else "FAIL"
        print(f"{status}: {case['name']}")

        if not passed:
            failures += 1
            print(f"  Expected text: {case['expected_text']}")
            print(f"  Result: {result}")

    print()
    return failures


def main() -> None:
    failures = run_retrieval_evals() + run_tool_evals()

    if failures:
        print(f"FAILED: {failures} eval(s) failed.")
        sys.exit(1)

    print("PASSED: all evals passed.")


if __name__ == "__main__":
    main()
