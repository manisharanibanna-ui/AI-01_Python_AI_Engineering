import os
import time

from dotenv import load_dotenv
from openai import OpenAI

# Load API key from .env
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# Connect to Groq using the OpenAI Python SDK
client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

MODEL = "openai/gpt-oss-120b"

messages = [
    {
        "role": "system",
        "content": "You are a helpful AI assistant. Explain concepts in simple language.",
    },
    {
        "role": "user",
        "content": "What is Machine Learning? Explain in three simple points.",
    },
]

# Compare two temperature settings
for temperature in [0, 1]:
    print("\n" + "=" * 50)
    print(f"TEMPERATURE: {temperature}")
    print("=" * 50)

    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=MODEL, messages=messages, temperature=temperature
    )

    latency = time.perf_counter() - start_time

    print("\nAI RESPONSE:")
    print(response.choices[0].message.content)

    print("\nTOKEN USAGE:")
    print("Input tokens:", response.usage.prompt_tokens)
    print("Output tokens:", response.usage.completion_tokens)
    print("Total tokens:", response.usage.total_tokens)

    print(f"Latency: {latency:.2f} seconds")
