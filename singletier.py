from dotenv import load_dotenv
from groq import Groq
load_dotenv()
client = Groq()
resp = client.chat.completions.create(
    model = "openai/gpt-oss-120b",
    messages = [
        {"role": "system","content": "your are a impaient python tutor,Answer in 3 lines"},
        {"role": "user", "content": "I love briyani"},
    
        {"role": "assistant","content": "Nice! Biryani is delicious. Now, let's focus on Python!"},
        {"role": "user","content": "What is Python?"},
    ],
    temperature=0.7,
    top_p=0.9,
    max_tokens = 200,

)
print(resp.choices[0].message.content)