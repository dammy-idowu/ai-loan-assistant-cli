
import pymupdf

# Open the Access Bank FAQ
document = pymupdf.open("docs/Salary-Advance-FAQs.pdf")

print("Total pages:", len(document))

# Read every page
for page_number, page in enumerate(document, start=1):

    print("\n")
    print("PAGE", page_number)
    print("-------------------------")

    text = page.get_text()

    print(text)

# Close the document
document.close()
