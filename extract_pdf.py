import PyPDF2
import os

pdf_path = "c:/AI HealthCare ChatBot/AI_HealthCareBot_Website/dataset medical.pdf"
out_path = "c:/AI HealthCare ChatBot/AI_HealthCareBot_Website/extracted_dataset.txt"

reader = PyPDF2.PdfReader(pdf_path)
text = ""
for page in reader.pages:
    text += page.extract_text() + "\n\n"

with open(out_path, "w", encoding="utf-8") as f:
    f.write(text)
print("Finished extracting text!")
