# Open the Practice Guide
with open("docs/loan_guide.txt", "r", encoding="utf-8") as file:

    # Read the entire document
    text = file.read()

# Display the document
print("PRACTICE GUIDE")
print("====================")

print(text)

# Display the total number of characters
print("\nTotal characters:", len(text))
