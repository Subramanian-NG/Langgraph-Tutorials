from pydantic import BaseModel, Field


class DiscountAnswer(BaseModel):
    original_price: float = Field(description="The original item price before discount.")
    discount_percent: float = Field(description="The discount percentage.")
    savings: float = Field(description="The amount saved because of the discount.")
    final_price: float = Field(description="The final price after applying the discount.")
    explanation: str = Field(description="A short human-readable explanation.")
