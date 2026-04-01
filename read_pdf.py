import PyPDF2
import sys
import json

def extract_text(pdf_path):
    try:
        reader = PyPDF2.PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        print("Successfully extracted text. Length:", len(text))
        print("First 1000 chars:")
        print(text[:1000])
    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    extract_text("c:/AI HealthCare ChatBot/AI_HealthCareBot_Website/dataset medical.pdf")
