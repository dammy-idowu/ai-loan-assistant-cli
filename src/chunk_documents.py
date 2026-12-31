import faiss
import pickle
import re
from sentence_transformers import SentenceTransformer

# 1. Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 2. Load the search index
index = faiss.read_index("data/document_index.faiss")

# 3. Load document information
with open("data/document_metadata.pkl", "rb") as file:
    chunks = pickle.load(file)

# 4. Ask a question
question = input("Ask a question: ")

# 5. Convert question into an embedding
question_embedding = model.encode(
    [question],
    convert_to_numpy=True,
    normalize_embeddings=True
)

# 6. Retrieve all document chunks
scores, results = index.search(
    question_embedding.astype("float32"),
    len(chunks)
)

# 7. Expand related keywords
synonyms = {
    "repay": ["repayment", "pay", "paid", "liquidate", "settle"],
    "early": ["before", "convenience"],
    "loan": ["salary", "advance", "borrowing"]
}

query_words = set(re.findall(r"\b\w+\b", question.lower()))

expanded_words = set(query_words)

for word in query_words:
    if word in synonyms:
        expanded_words.update(synonyms[word])

# 8. Combine semantic and keyword scores
ranked_results = []

for position, result in enumerate(results[0]):

    chunk = chunks[result]

    text_words = set(
        re.findall(r"\b\w+\b", chunk["text"].lower())
    )

    keyword_matches = expanded_words.intersection(text_words)

    keyword_score = len(keyword_matches) / max(len(expanded_words), 1)

    semantic_score = float(scores[0][position])

    final_score = semantic_score + (0.20 * keyword_score)

    ranked_results.append({
        "chunk": chunk,
        "score": final_score,
        "semantic_score": semantic_score,
        "keyword_score": keyword_score
    })

# 9. Sort results
ranked_results.sort(
    key=lambda item: item["score"],
    reverse=True
)

# 10. Display the top three results
print("\nRETRIEVED DOCUMENT PASSAGES")
print("============================")

for rank, item in enumerate(ranked_results[:3], start=1):

    chunk = item["chunk"]

    print(f"\nResult {rank}")
    print("Source:", chunk["source"])
    print("Section/Page:", chunk["id"])
    print("Final score:", round(item["score"], 3))
    print("Semantic score:", round(item["semantic_score"], 3))
    print("Keyword score:", round(item["keyword_score"], 3))
    print("Text:", chunk["text"])