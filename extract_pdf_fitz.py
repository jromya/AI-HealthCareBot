import fitz  # PyMuPDF
import json
import re

pdf_path = "c:/AI HealthCare ChatBot/AI_HealthCareBot_Website/dataset medical.pdf"
out_path = "c:/AI HealthCare ChatBot/AI_HealthCareBot_Website/extracted_dataset.txt"

print("Starting extraction using PyMuPDF...")
try:
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text() + "\n\n"
        
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
        
    print(f"Successfully extracted {len(text)} characters to {out_path}")
    print("First 1000 characters:")
    print(text[:1000])
except Exception as e:
    print(f"Extraction failed: {str(e)}")
