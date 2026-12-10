
import faiss
import numpy as np
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Read document
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

if not text.strip():
    print("data.txt is empty!")
    exit()

# Split text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = splitter.split_text(text)

if not chunks:
    print("No text chunks found!")
    exit()

# Create embeddings
embeddings = []

for chunk in chunks:
    result = ollama.embeddings(
        model="nomic-embed-text",
        prompt=chunk
    )
    embeddings.append(result["embedding"])

# Convert into NumPy array
embedding_matrix = np.array(embeddings, dtype="float32")

# Check dimensions
print("Embedding shape:", embedding_matrix.shape)

if embedding_matrix.ndim != 2:
    print("Invalid embedding format!")
    exit()

# Create FAISS index
dimension = embedding_matrix.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embedding_matrix)

print("Documents indexed!")
print("Total chunks:", len(chunks))

# Save index
faiss.write_index(index, "faiss_index.bin")

# Ask question
question = input("Ask a question: ")

# Create question embedding
query_embedding = ollama.embeddings(
    model="nomic-embed-text",
    prompt=question
)["embedding"]

query_vector = np.array(
    [query_embedding], dtype="float32"
)

# Search similar chunks
k = min(2, len(chunks))
distances, indices = index.search(query_vector, k)

# Retrieve context
context = "\n".join(
    chunks[i] for i in indices[0] if i != -1
)

# Generate answer
prompt = f"""
Answer using the context below.

Context:
{context}

Question:
{question}
"""

response = ollama.chat(
    model="llama3.2:latest",
    messages=[
        {"role": "user", "content": prompt}
    ]
)

print("\nAnswer:\n")
print(response["message"]["content"])
