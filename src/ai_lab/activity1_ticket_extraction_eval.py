import os
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

# Load API key
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

MODEL = "openai/gpt-oss-120b"


# Define the structured ticket model
class ExtractedTicket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    summary: str = Field(min_length=5)
    priority: Literal["Critical", "High", "Medium", "Low"]


# Load the first 20 tickets
df = pd.read_csv("data/tickets_labelled.csv").head(20)

valid_count = 0
failed_count = 0
total_retries = 0

print("========== 20 TICKET STRUCTURED EXTRACTION ==========")

for _, row in df.iterrows():
    ticket = {
        "ticket_id": str(row["ticket_id"]),
        "title": str(row["title"]),
        "description": str(row["description"]),
        "channel": str(row["channel"]),
    }

    messages = [
        {
            "role": "system",
            "content": (
                "Extract support ticket information. "
                "Create a concise summary and classify priority. "
                "Use only Critical, High, Medium, or Low. "
                "Return the requested structured output."
            ),
        },
        {"role": "user", "content": f"Extract this ticket:\n{ticket}"},
    ]

    extracted = None

    # Initial attempt plus up to 2 retries
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "extracted_ticket",
                        "strict": True,
                        "schema": ExtractedTicket.model_json_schema(),
                    },
                },
            )

            result = response.choices[0].message.content
            extracted = ExtractedTicket.model_validate_json(result)
            break

        except ValidationError as error:
            if attempt < 2:
                total_retries += 1
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous output failed validation. "
                            "Correct the output and try again. "
                            f"Validation error: {error}"
                        ),
                    }
                )
            else:
                print(f"FAILED: {ticket['ticket_id']} - Validation error")

    if extracted:
        valid_count += 1
        print(
            f"VALID: {extracted.ticket_id} | {extracted.priority} | {extracted.summary}"
        )
    else:
        failed_count += 1

total = len(df)
valid_percentage = (valid_count / total) * 100

print("\n========== EVALUATION SUMMARY ==========")
print("Total tickets:", total)
print("Valid outputs:", valid_count)
print("Failed outputs:", failed_count)
print("Validation retries:", total_retries)
print(f"Valid output percentage: {valid_percentage:.2f}%")

if valid_percentage >= 95:
    print("RESULT: PASS")
else:
    print("RESULT: NEEDS IMPROVEMENT")
