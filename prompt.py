from dotenv import load_dotenv
from groq import Groq
load_dotenv()
client = Groq()
messages = [
    {
        "role": "system",
        "content": """You are a sentiment classification assistant.
        Classify restaurant reviews as Positive, Negative, or Mixed.

        Example:
        user: Food was delicious but service was slow.
        assistant:
        step1-> Food was delicious (positive).
        step2-> Service was slow (negative).
        result-> Mixed"""
    },
]
resp = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=0.7,
        top_p=0.9,
        max_tokens=200,
    )

messages.append({"role": "assistant", "content": resp.choices[0].message.content})

print(resp.choices[0].message.content)
