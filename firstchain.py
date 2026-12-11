
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Load API key
load_dotenv()

# 2. Initialize LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY")
)

# 3. Create prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly teacher."),
    ("human", "Explain {topic} to a {level} student.")
])

# 4. Create chain
chain = prompt | llm | StrOutputParser()

# 5. Stream the response
for chunk in chain.stream({
    "topic": "cosine similarity",
    "level": "beginner"
}):
    print(chunk, end="", flush=True)
