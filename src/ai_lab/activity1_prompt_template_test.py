import os

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

MODEL = "openai/gpt-oss-120b"

# Load versioned prompt template
with open("prompts/ticket_classifier_v1.txt", encoding="utf-8") as file:
    prompt_template = file.read()

# Load dataset
df = pd.read_csv("data/tickets_labelled.csv")

# Select five tickets for testing
test_tickets = df.head(5)

# Select one example dynamically for each priority
example_data = df.iloc[5:]
few_shot_examples = []

for priority in ["Critical", "High", "Medium", "Low"]:
    matching = example_data[example_data["priority"] == priority]

    if not matching.empty:
        example = matching.iloc[0]

        few_shot_examples.append(
            f"""<example>
<input>
Title: {example["title"]}
Description: {example["description"]}
</input>
<output>
Priority: {priority}
Reason: Example classification from the labelled dataset.
</output>
</example>"""
        )

examples_text = "\n".join(few_shot_examples)

print("========== DYNAMIC FEW-SHOT TESTING ==========")
print("Prompt version: v1")
print("Model:", MODEL)
print("Dynamic examples selected:", len(few_shot_examples))

results = []

for _, row in test_tickets.iterrows():
    ticket_text = (
        f"Ticket ID: {row['ticket_id']}\n"
        f"Title: {row['title']}\n"
        f"Description: {row['description']}\n"
        f"Channel: {row['channel']}"
    )

    prompt = prompt_template.replace("{{ticket_text}}", ticket_text).replace(
        "{{few_shot_examples}}", examples_text
    )

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "Follow the supplied ticket classification template carefully.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )

    output = response.choices[0].message.content

    results.append(
        {
            "ticket_id": row["ticket_id"],
            "expected_priority": row["priority"],
            "output": output,
        }
    )

    print("\n" + "=" * 50)
    print("TICKET:", row["ticket_id"])
    print("EXPECTED PRIORITY:", row["priority"])
    print("LLM OUTPUT:")
    print(output)

os.makedirs("reports", exist_ok=True)

with open("reports/activity1_prompt_test_results.txt", "w", encoding="utf-8") as file:
    for result in results:
        file.write(f"Ticket: {result['ticket_id']}\n")
        file.write(f"Expected: {result['expected_priority']}\n")
        file.write(result["output"] + "\n")
        file.write("-" * 50 + "\n")

print("\n========== TEST SUMMARY ==========")
print("Prompt version: v1")
print("Test inputs:", len(results))
print("Dynamic examples selected:", len(few_shot_examples))
print("Results saved to: reports/activity1_prompt_test_results.txt")
