import json
import os

DATASET_PATH = r"c:\Users\karan\OneDrive\Desktop\AI_HealthCareBot_Website Final\medical_dataset.json"

new_entries = [
    {
        "question": "What is a dark spot on skin?",
        "answer": "A dark spot (lesion) can be a benign mole, freckle, or potentially a serious condition like Melanoma. If it is asymmetric, irregular, or changing, it requires immediate clinical evaluation."
    },
    {
        "question": "What is Melanoma?",
        "answer": "Melanoma is a serious type of skin cancer that develops in the cells (melanocytes) that produce melanin. It often appears as a dark, irregular spot or a changing mole."
    },
    {
        "question": "What are the symptoms of Melanoma?",
        "answer": "The symptoms of Melanoma follow the ABCDE rule: Asymmetry, Border irregularity, Color variation (dark/black/brown), Diameter greater than 6mm, and Evolving shape or size."
    },
    {
        "question": "How to treat Melanoma?",
        "answer": "Treatment typically involves surgical excision of the lesion. Advanced cases may require radiation, chemotherapy, or immunotherapy. Early detection is clinical critical."
    },
    {
        "question": "I have an asymmetric dark spot on my arm",
        "answer": "An asymmetric dark spot is a significant clinical indicator for Melanoma. You should consult a dermatologist immediately for a biopsy. Avoid sun exposure and monitor for growth."
    },
    {
        "question": "Irregular dark patch skin",
        "answer": "Irregular dark patches can indicate malignant melanoma or dysplastic nevi. Clinical examination using dermoscopy is recommended to assess risk."
    }
]

if os.path.exists(DATASET_PATH):
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    data.extend(new_entries)
    
    with open(DATASET_PATH, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)
    
    print(f"Successfully added {len(new_entries)} entries to {DATASET_PATH}")
else:
    print(f"Error: {DATASET_PATH} not found.")
