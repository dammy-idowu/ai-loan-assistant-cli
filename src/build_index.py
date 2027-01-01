import json
import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load the document chunks
with open("data/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Loaded document chunks:", len(chunks))

# 2. Load the embedding model
print("\nLoading embedding model...")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Embedding model loaded successfully.")

# 3. Extract text from all chunks
texts = [chunk["text"] for chunk in chunks]

# 4. Convert text into embeddings
print("\nCreating embeddings...")

embeddings = model.encode(
    texts,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Embeddings created:", embeddings.shape)

# 5. Create FAISS search index
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(embeddings.astype("float32"))

# 6. Create folder for the index
os.makedirs("data", exist_ok=True)

# 7. Save the search index
faiss.write_index(index, "data/document_index.faiss")

# 8. Save the document information
with open("data/document_metadata.pkl", "wb") as file:
    pickle.dump(chunks, file)

print("\nSEARCH INDEX CREATED SUCCESSFULLY")
print("Total searchable chunks:", index.ntotal)
print("Embedding dimensions:", dimension)
print("Saved: data/document_index.faiss")
print("Saved: data/document_metadata.pkl")