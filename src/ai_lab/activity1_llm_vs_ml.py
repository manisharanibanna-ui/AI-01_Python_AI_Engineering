import json
import os
import time

import pandas as pd
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# Load API configuration
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1",
    timeout=30.0,
    max_retries=2,
)

MODEL = "openai/gpt-oss-120b"
INPUT_PRICE_PER_MILLION = 0.15
OUTPUT_PRICE_PER_MILLION = 0.60

PRIORITIES = ["Critical", "High", "Medium", "Low"]


# Structured output schema
class TicketClassification(BaseModel):
    priority: str
    reason: str


# Load dataset
data = pd.read_csv("data/tickets_labelled.csv")

data["text"] = data["title"].fillna("") + " " + data["description"].fillna("")

X = data["text"]
y = data["priority"]

# Reproduce the exact AI02 test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Few-shot examples selected only from training data
train_data = data.loc[X_train.index]

few_shot_examples = []

for priority in PRIORITIES:
    matching = train_data[train_data["priority"] == priority]

    if not matching.empty:
        row = matching.iloc[0]
        few_shot_examples.append(
            f"Ticket: {row['title']} - {row['description']}\nPriority: {priority}"
        )

few_shot_text = "\n\n".join(few_shot_examples)


def classify_ticket(ticket_text, mode):
    system_prompt = """
    You are a customer support ticket priority classifier.

    Classify each ticket using exactly one priority:
    Critical, High, Medium, or Low.

    Critical: Complete production outage or severe business disruption.
    High: Major functionality unavailable or many users affected.
    Medium: Functional issue with limited impact.
    Low: Minor issue or cosmetic improvement.

    Return a short reason for the classification.
    """

    if mode == "few-shot":
        user_prompt = (
            "Use these labelled examples as guidance:\n\n"
            + few_shot_text
            + "\n\nClassify this ticket:\n"
            + ticket_text
        )
    else:
        user_prompt = "Classify this ticket:\n" + ticket_text

    start_time = time.perf_counter()

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "ticket_classification",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "priority": {"type": "string", "enum": PRIORITIES},
                            "reason": {"type": "string"},
                        },
                        "required": ["priority", "reason"],
                        "additionalProperties": False,
                    },
                },
            },
            temperature=0,
        )

        latency = time.perf_counter() - start_time

        content = response.choices[0].message.content

        if not content:
            raise ValueError("Empty response received from model")

        result = TicketClassification.model_validate_json(content)

        if result.priority not in PRIORITIES:
            raise ValueError("Invalid priority returned by model")

    except RateLimitError as e:
        raise RuntimeError("API rate limit exceeded. Please try again later.") from e

    except APITimeoutError as e:
        raise RuntimeError("API request timed out.") from e

    except APIConnectionError as e:
        raise RuntimeError("Unable to connect to LLM API.") from e

    except APIStatusError as e:
        raise RuntimeError(f"LLM API error. Status code: {e.status_code}") from e

    except ValidationError as e:
        raise ValueError("Invalid structured output received from model.") from e

    usage = response.usage

    return {
        "priority": result.priority,
        "reason": result.reason,
        "latency": latency,
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


# Evaluate both LLM approaches
all_results = {}

for mode in ["zero-shot", "few-shot"]:
    print("\n" + "=" * 55)
    print("RUNNING:", mode.upper())
    print("=" * 55)

    predictions = []
    latencies = []
    input_tokens = 0
    output_tokens = 0

    for position, index in enumerate(X_test.index, start=1):
        row = data.loc[index]

        ticket_text = f"Title: {row['title']}\nDescription: {row['description']}"

        result = classify_ticket(ticket_text, mode)

        predictions.append(result["priority"])
        latencies.append(result["latency"])
        input_tokens += result["input_tokens"]
        output_tokens += result["output_tokens"]

        print(
            f"{position}/{len(X_test)} | "
            f"Expected: {y.loc[index]} | "
            f"Predicted: {result['priority']} | "
            f"Latency: {result['latency']:.2f}s"
        )

    estimated_cost = (
        input_tokens * INPUT_PRICE_PER_MILLION / 1_000_000
        + output_tokens * OUTPUT_PRICE_PER_MILLION / 1_000_000
    )

    cost_per_1000 = estimated_cost / len(X_test) * 1000

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test, predictions, labels=PRIORITIES, average="macro", zero_division=0
    )

    all_results[mode] = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "p95_latency": float(pd.Series(latencies).quantile(0.95)),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "average_latency": sum(latencies) / len(latencies),
        "estimated_cost_usd": estimated_cost,
        "cost_per_1000_tickets_usd": cost_per_1000,
        "predictions": predictions,
    }

    print("\nAccuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("P95 latency:", round(all_results[mode]["p95_latency"], 3), "seconds")
    print("Estimated API cost: $", round(estimated_cost, 6))
    print("Cost per 1000 tickets: $", round(cost_per_1000, 4))


# Save results
os.makedirs("reports", exist_ok=True)

with open("reports/activity1_llm_comparison.json", "w", encoding="utf-8") as file:
    json.dump(
        {
            "model": MODEL,
            "test_samples": len(X_test),
            "results": {
                mode: {
                    key: value for key, value in result.items() if key != "predictions"
                }
                for mode, result in all_results.items()
            },
        },
        file,
        indent=4,
    )

print("\nComparison results saved successfully.")
print("File: reports/activity1_llm_comparison.json")
