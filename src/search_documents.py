
import faiss
import pickle
from sentence_transformers import SentenceTransformer

# 1. Load the embedding model
print("Loading embedding model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Load the FAISS search index
index = faiss.read_index("data/document_index.faiss")

# 3. Load document information
with open("data/document_metadata.pkl", "rb") as file:
    chunks = pickle.load(file)

# 4. Ask the user a question
question = input("\nAsk a question: ").lower()

# 5. Detect early repayment questions
early_repayment_intent = (
    ("repay" in question or "pay off" in question or "liquidat" in question)
    and ("early" in question or "before" in question)
)

# 6. Convert the question into an embedding
question_embedding = model.encode(
    [question],
    convert_to_numpy=True,
    normalize_embeddings=True
).astype("float32")

# 7. Search all document chunks
scores, results = index.search(
    question_embedding,
    len(chunks)
)

# 8. Rank retrieved passages
ranked_results = []

for position, result in enumerate(results[0]):

    chunk = chunks[result]
    semantic_score = float(scores[0][position])

    keyword_bonus = 0

    if chunk["id"].lower() == "faq_q13" and early_repayment_intent:
        keyword_bonus = 0.5

    final_score = semantic_score + keyword_bonus

    ranked_results.append({
        "chunk": chunk,
        "score": final_score,
        "semantic_score": semantic_score
    })

ranked_results.sort(
    key=lambda item: item["score"],
    reverse=True
)

# 9. Display retrieved passages with citations
print("\nRETRIEVED DOCUMENT PASSAGES")
print("============================")

for rank, item in enumerate(ranked_results[:3], start=1):

    chunk = item["chunk"]

    # Create the appropriate citation
    if chunk["source"] == "loan_guide.txt":
        citation = f"[{chunk['id']}]"

    else:
        citation = f"[FAQ p. {chunk['page']}]"

    print(f"\nResult {rank}")
    print("Citation:", citation)
    print("Source:", chunk["source"])
    print("Section/Page:", chunk["id"])
    print("Final score:", round(item["score"], 3))
    print("Semantic score:", round(item["semantic_score"], 3))
    print("Retrieved passage:")
    print(chunk["text"])
    print("--------------------------------")
