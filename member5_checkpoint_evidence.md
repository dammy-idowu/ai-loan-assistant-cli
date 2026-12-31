Member 5: Document Retrieval and Citations
1. Role and Objective
My responsibility was to make the Practice Guide and Salary Advance FAQ searchable and ensure that retrieved passages include citations identifying their source.
2. Implementation Completed
•	Extracted text from loan_guide.txt.
•	Extracted text from all four pages of Salary-Advance-FAQs.pdf.
•	Divided the documents into 29 searchable chunks:
o	12 Practice Guide sections (G1–G12).
o	15 individual FAQ questions (FAQ_Q1–FAQ_Q15).
o	2 additional page-level chunks (pages 3 and 4).
•	Generated text embeddings using sentence-transformers/all-MiniLM-L6-v2.
•	Created a FAISS search index containing 29 chunks, with 384-dimensional embeddings.
•	Implemented semantic retrieval and source citation display.
3. Retrieval Tests
Test 1: Practice Guide
Question: What does class 1 mean?
Expected source: Practice Guide, section G4.
Actual result: G4 was retrieved as the first result.
Citation displayed: [G4]
Outcome: Passed.
Test 2: Salary Advance FAQ
Question: According to the FAQ, can I repay Salary Advance early?
Expected source: Salary Advance FAQ, question 13, page 2.
Actual result: FAQ_Q13 was retrieved as the first result.
Citation displayed: [FAQ p. 2]
Outcome: Passed.
4. Citation Approach
For Practice Guide passages, the system displays the section identifier, for example [G4].
For FAQ passages, the system displays the page number, for example [FAQ p. 2].
This allows users to identify the document location supporting a retrieved passage.
5. Tools and Technologies
•	Python
•	PyMuPDF
•	Sentence Transformers
•	FAISS
•	NumPy
•	Pickle
•	Visual Studio Code
6. Current Status
Both required retrieval tests passed. The search index and document metadata have been generated and saved in the project's data folder.
The next step is to integrate the retrieval functionality with the team's main assistant and verify that answers display the appropriate supporting citations.
Member: 5 – Document Retrieval and Citations
