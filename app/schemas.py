from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class QueryIntent(StrEnum):
    ORDER_STATUS = "order_status"
    PRODUCT_INQUIRY = "product_inquiry"
    CUSTOMER_ORDERS = "customer_orders"
    CANCEL_ORDER = "cancel_order"
    GENERAL_SUPPORT = "general_support"


class UrgencyLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class OrderTriageResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: QueryIntent = Field(
        description="Primary customer intent classified into a closed domain category."
    )
    urgency: UrgencyLevel = Field(
        description="Estimated urgency level based on customer tone and request impact."
    )
    order_number: str | None = Field(
        default=None,
        pattern=r"^ORD-\d+$",
        description="Explicit order number in format ORD-<digits>, or null if not mentioned.",
    )
    customer_email: str | None = Field(
        default=None,
        pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
        description="Explicit customer email address if mentioned, otherwise null.",
    )
    product_query: str | None = Field(
        default=None,
        max_length=120,
        description="Product name, SKU, or category mentioned by the user, or null if none.",
    )
    summary: str = Field(
        min_length=3,
        max_length=240,
        description="Concise one-sentence summary of the customer request.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model self-reported confidence score between 0.0 and 1.0.",
    )


TRIAGE_SYSTEM_PROMPT = (
    "You are a backend triage classifier for an e-commerce support system. "
    "Analyze the customer message and return ONLY a JSON object strictly matching the schema. "
    "Rules:\n"
    "- Never invent an order_number or customer_email; return null if not explicitly present.\n"
    "- Normalize valid order numbers to uppercase format ORD-<digits> (e.g., ORD-1001).\n"
    "- Keep summary concise (max 240 chars) and factual."
)
