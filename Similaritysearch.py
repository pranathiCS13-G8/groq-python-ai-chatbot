from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-v2")
texts = ["I love dogs", "Puppies are adorable",
         "Python is a programming language", "I write code in Java"]
emb = model.encode(texts)
print(emb.shape)                  # (4, 384)
print(model.similarity(emb, emb)) # 4x4 cosine matrix