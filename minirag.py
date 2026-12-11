
import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# 1. Initialize embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY")
)

# 3. Sample documents
docs = [
    "Our website crashed because the server ran out of memory.",
    "The database connection failed due to incorrect credentials.",
    "Our application had a slow response because of network issues.",
    "The frontend had a display problem due to a CSS error."
]

# 4. Convert documents into embeddings
doc_emb = model.encode(
    docs,
    convert_to_tensor=True,
    normalize_embeddings=True
)

# 5. Ask questions using RAG
def ask(question):

    q = model.encode(
        question,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    hits = util.semantic_search(q, doc_emb, top_k=3)[0]

    context = "\n".join(
        docs[h["corpus_id"]] for h in hits
    )

    return llm.invoke(
        f"Answer only from this context:\n{context}\n\nQuestion: {question}"
    ).content


# 6. Test
print(ask("What went wrong with our tech?"))
