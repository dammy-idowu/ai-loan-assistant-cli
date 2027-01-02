# src/rag.py
import os
import re
from typing import List, Dict, Optional
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOC_PATHS = [
    "data/Salary-Advance-FAQs.pdf",
    "data/loan_guide.txt",
]

# Build a dual-document retriever that can handle both PDF and TXT files, splitting them into chunks for retrieval.
class DualDocumentRetriever:
    def __init__(self, paths: List[str]) -> None:
        self.chunks: List[Dict[str, str]] = []

        for path in paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing required document: {path}")

            doc_name = os.path.basename(path)
            if path.lower().endswith(".pdf"):                                       # path to read .pdf file and extract text
                self._load_pdf(path, doc_name)
            elif path.lower().endswith(".txt"):                                     # path to read .txt file and extract text
                self._load_txt(path, doc_name)

        self.vectorizer = TfidfVectorizer(stop_words="english")                     # convert raw text into TF-IDF vectors for similarity search using TfidVectorizer
        corpus = [c["text"] for c in self.chunks]
        self.matrix = self.vectorizer.fit_transform(corpus) if corpus else None

    def _load_pdf(self, path: str, doc_name: str) -> None:                          # loads a PDF file, extracts text, and splits it into chunks for retrieval
        reader = PdfReader(path)
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 30]
            if not paragraphs:
                paragraphs = [text]
            for para in paragraphs:
                self.chunks.append({
                    "source": doc_name,
                    "citation": f"{doc_name} (Page {page_num})",
                    "text": para,
                })

    def _load_txt(self, path: str, doc_name: str) -> None:                            # loads a TXT file, extracts text, and splits it into chunks for retrieval
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        blocks = [b.strip() for b in re.split(r"\n\s*\n", content) if len(b.strip()) > 20]
        for idx, block in enumerate(blocks, start=1):
            first_line = block.splitlines()[0].strip()
            if len(first_line) < 80 and (
                first_line.endswith(":")
                or first_line.startswith("#")
                or re.match(r"^(\d+[\.\)]|Section\s+\d+)", first_line, re.IGNORECASE)
            ):
                section = first_line.lstrip("#").strip()
            else:
                section = f"Section {idx}"

            self.chunks.append({
                "source": doc_name,
                "citation": f"{doc_name} ({section})",
                "text": block,
            })

    def query_both_docs(self, question: str, top_k_per_doc: int = 2) -> str:
        """Retrieves top matching passages from EACH local document."""
        if not self.chunks or self.matrix is None:
            return "No document text indexed."

        q_vec = self.vectorizer.transform([question])                                 # converts user input question into TF-IDF vector for similarity search
        scores = cosine_similarity(q_vec, self.matrix).flatten()

        by_doc: Dict[str, List[tuple]] = {}
        for idx, chunk in enumerate(self.chunks):
            by_doc.setdefault(chunk["source"], []).append((scores[idx], chunk))

        evidence_blocks = []
        for doc_name, scored_list in by_doc.items():
            scored_list.sort(key=lambda x: x[0], reverse=True)
            for score, chunk in scored_list[:top_k_per_doc]:
                evidence_blocks.append(
                    f"[Source: {chunk['citation']}]\n{chunk['text']}"
                )

        return "\n\n---\n\n".join(evidence_blocks) if evidence_blocks else "No matching evidence found."


_retriever: Optional[DualDocumentRetriever] = None


def search_local_documents(query: str) -> str:
    global _retriever
    if _retriever is None:
        _retriever = DualDocumentRetriever(DOC_PATHS)
    return _retriever.query_both_docs(query)
