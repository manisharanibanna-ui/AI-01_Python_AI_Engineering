import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

# Load API key
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

MODEL = "openai/gpt-oss-120b"


# PART 1: PYDANTIC STRUCTURED OUTPUT


class ExtractedInvoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invoice_number: str = Field(description="Invoice number")
    vendor: str = Field(description="Vendor or company name")
    amount: float = Field(description="Total invoice amount")
    currency: str = Field(description="Currency code")
    due_date: str = Field(description="Payment due date")


invoice_text = """
Invoice Number: INV-2026-101
Vendor: ABC Technologies
Total Amount: 15000
Currency: INR
Due Date: 2026-12-20
"""

print("\n========== STRUCTURED OUTPUT ==========")

response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": "Extract invoice details accurately. Return only the requested structured fields.",
        },
        {
            "role": "user",
            "content": f"Extract invoice information from this text:\n{invoice_text}",
        },
    ],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "extracted_invoice",
            "strict": True,
            "schema": ExtractedInvoice.model_json_schema(),
        },
    },
)

invoice_json = response.choices[0].message.content
invoice = ExtractedInvoice.model_validate_json(invoice_json)

print("Extracted Invoice:")
print(invoice.model_dump_json(indent=2))


# PART 2: FUNCTION CALLING


def get_exchange_rate(currency: str) -> dict:
    """Return a sample exchange rate against INR."""
    sample_rates = {"USD": 83.0, "EUR": 90.0, "GBP": 105.0}

    currency = currency.upper()

    if currency not in sample_rates:
        return {"error": f"Sample rate unavailable for {currency}"}

    return {
        "currency": currency,
        "base_currency": "INR",
        "sample_rate": sample_rates[currency],
        "note": "Illustrative sample rate, not a live market rate.",
    }


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "Get the sample exchange rate of a currency against INR.",
            "parameters": {
                "type": "object",
                "properties": {
                    "currency": {
                        "type": "string",
                        "description": "Three-letter currency code such as USD, EUR, or GBP.",
                    }
                },
                "required": ["currency"],
                "additionalProperties": False,
            },
        },
    }
]

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant. Use the get_exchange_rate tool when asked for an exchange rate. Clearly state that the returned rate is a sample rate.",
    },
    {"role": "user", "content": "What is the sample exchange rate of USD against INR?"},
]

print("\n========== FUNCTION CALLING ==========")

response = client.chat.completions.create(
    model=MODEL, messages=messages, tools=tools, tool_choice="auto"
)

# Handle the tool-call round trip
while response.choices[0].message.tool_calls:
    assistant_message = response.choices[0].message
    messages.append(assistant_message)

    for tool_call in assistant_message.tool_calls:
        function_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)

        print("Function requested:", function_name)
        print("Arguments:", arguments)

        if function_name == "get_exchange_rate":
            result = get_exchange_rate(**arguments)
        else:
            result = {"error": "Unknown function"}

        print("Function result:", result)

        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result),
            }
        )

    response = client.chat.completions.create(
        model=MODEL, messages=messages, tools=tools, tool_choice="auto"
    )

print("\nFinal Assistant Response:")
print(response.choices[0].message.content)
