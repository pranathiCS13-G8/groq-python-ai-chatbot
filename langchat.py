
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_core.messages import (
    BaseMessage, SystemMessage, HumanMessage, AIMessage
)

# Load API key
load_dotenv()

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY")
)

# Create conversation history
history: list[BaseMessage] = [
    SystemMessage(content="You are a friendly teacher."),
    HumanMessage(content="My name is Ravi. What is an embedding?")
]

# Send conversation to AI
reply = llm.invoke(history)

print(reply.content)
print(reply.usage_metadata)

# Add AI response to history
history.append(reply)

# Ask another question
history.append(HumanMessage(content="What is my name?"))

print(llm.invoke(history).content)

# Check message types
for m in history:
    print(m.type, "->", isinstance(m, BaseMessage))
