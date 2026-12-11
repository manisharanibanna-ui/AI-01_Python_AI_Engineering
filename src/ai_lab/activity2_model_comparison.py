import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

models = [
    {
        "name": "GPT-OSS 120B",
        "id": "openai/gpt-oss-120b",
        "input_price": 0.33,
        "output_price": 0.71,
    },
    {
        "name": "GPT-OSS 20B",
        "id": "openai/gpt-oss-20b",
        "input_price": 0.17,
        "output_price": 0.36,
    },
]

messages = [
    {
        "role": "system",
        "content": "You are a helpful AI assistant. Explain concepts simply.",
    },
    {
        "role": "user",
        "content": "What is Machine Learning? Explain in three simple points.",
    },
]

for model in models:
    print("\n" + "=" * 50)
    print("MODEL:", model["name"])
    print("=" * 50)

    start = time.perf_counter()

    response = client.chat.completions.create(
        model=model["id"], messages=messages, temperature=0
    )

    latency = time.perf_counter() - start

    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    total_tokens = response.usage.total_tokens

    input_cost = input_tokens * model["input_price"] / 1_000_000
    output_cost = output_tokens * model["output_price"] / 1_000_000
    total_cost = input_cost + output_cost

    print("Response:")
    print(response.choices[0].message.content)

    print("\nUsage:")
    print("Input tokens:", input_tokens)
    print("Output tokens:", output_tokens)
    print("Total tokens:", total_tokens)

    print(f"Latency: {latency:.2f} seconds")
    print(f"Estimated cost: ${total_cost:.8f}")
