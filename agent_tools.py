from datetime import datetime

from langchain.tools import tool


@tool
def get_current_time() -> str:
    """Get the current local date and time.

    Use this when the user asks about the current time, current date, or "now".
    """
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")


@tool
def add_numbers(a: float, b: float) -> float:
    """Add two numbers together.

    Use this when the user asks for a sum, addition, or "plus" calculation.
    """
    return a + b


@tool
def multiply_numbers(a: float, b: float) -> float:
    """Multiply two numbers together.

    Use this when the user asks for multiplication, a product, or "times" calculation.
    """
    return a * b


@tool
def calculate_discount(price: float, discount_percent: float) -> str:
    """Calculate the final price after a percentage discount.

    Use this when the user asks for a sale price, discount, markdown, or final
    cost after a percentage discount.
    """
    if price < 0:
        return "Invalid input: price must be greater than or equal to 0."

    if discount_percent < 0 or discount_percent > 100:
        return "Invalid input: discount_percent must be between 0 and 100."

    savings = price * (discount_percent / 100)
    final_price = price - savings
    return (
        f"Original price: {price:.2f}; "
        f"discount: {discount_percent:.2f}%; "
        f"savings: {savings:.2f}; "
        f"final price: {final_price:.2f}"
    )


TOOLS = [get_current_time, add_numbers, multiply_numbers, calculate_discount]
