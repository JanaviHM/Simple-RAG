from google import genai
from dotenv import load_dotenv
import os
import faiss
import numpy as np

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Load document
with open("Documents/sample.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Create chunks
chunk_size = 100
chunks = []

for i in range(0, len(text), chunk_size):
    chunks.append(text[i:i + chunk_size])

# Generate embeddings
embeddings = []

for chunk in chunks:
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=chunk
    )

    embedding = response.embeddings[0].values
    embeddings.append(embedding)

# Convert embeddings to NumPy array
embedding_matrix = np.array(embeddings, dtype="float32")

# Create FAISS index
dimension = embedding_matrix.shape[1]
index = faiss.IndexFlatL2(dimension)

# Add embeddings to FAISS
index.add(embedding_matrix)

# User query
query = input("\nAsk a question: ")

# Convert query into an embedding
response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=query
)

query_embedding = np.array(
    [response.embeddings[0].values],
    dtype="float32"
)

# Search FAISS
k = 2
distances, indices = index.search(query_embedding, k)

# Display retrieved chunks
print("\nQuery:", query)
print("\nRetrieved chunks:\n")

for i, idx in enumerate(indices[0]):
    print(f"Result {i + 1}")
    print("Chunk:", chunks[idx])
    print("Distance:", distances[0][i])
    print("-" * 50)
# Build context from retrieved chunks
context = "\n".join(chunks[idx] for idx in indices[0])

prompt = f"""
Answer the user's question using only the context below.

Context:
{context}

Question:
{query}
"""

# Generate final answer
response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents=prompt
)

print("\nFinal Answer:")
print(response.text)
print("Number of vectors stored:", index.ntotal)
print("Vector dimension:", dimension)


