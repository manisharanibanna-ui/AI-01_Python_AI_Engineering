import os

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# Load API key
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

MODEL = "openai/gpt-oss-120b"

# Load versioned prompt template
with open("prompts/ticket_classifier_v1.txt", encoding="utf-8") as file:
    prompt_template = file.read()

# Load five tickets from the dataset
df = pd.read_csv("data/tickets_labelled.csv").head(5)

print("========== PROMPT TEMPLATE TESTING ==========")
print("Prompt version: v1")
print("Model:", MODEL)

results = []

for _, row in df.iterrows():
    ticket_text = (
        f"Ticket ID: {row['ticket_id']}\n"
        f"Title: {row['title']}\n"
        f"Description: {row['description']}\n"
        f"Channel: {row['channel']}"
    )

    prompt = prompt_template.replace("{{ticket_text}}", ticket_text)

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

    results.append({"ticket_id": row["ticket_id"], "output": output})

    print("\n" + "=" * 50)
    print("TICKET:", row["ticket_id"])
    print("TITLE:", row["title"])
    print("LLM OUTPUT:")
    print(output)

# Save test results
os.makedirs("reports", exist_ok=True)

with open("reports/activity1_prompt_test_results.txt", "w", encoding="utf-8") as file:
    for result in results:
        file.write(f"Ticket: {result['ticket_id']}\n")
        file.write(result["output"] + "\n")
        file.write("-" * 50 + "\n")

print("\n========== TEST SUMMARY ==========")
print("Prompt version: v1")
print("Total test inputs:", len(results))
print("Results saved to: reports/activity1_prompt_test_results.txt")
