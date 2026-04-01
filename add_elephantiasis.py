import json
import os

FILE_PATH = r'c:\Users\karan\OneDrive\Desktop\AI_HealthCareBot_Website Final\medical_dataset.json'

new_entries = [
    {
        "question": "What is Elephantiasis (Lymphatic Filariasis)?",
        "answer": "Elephantiasis, also known as Lymphatic Filariasis, is a chronic medical condition characterized by extreme swelling and thickening of the skin and underlying tissues, most commonly affecting the legs and genitals. It is caused by parasitic worms (filarial parasites) that are transmitted to humans through mosquito bites and live in the lymphatic system."
    },
    {
        "question": "What are the common symptoms of Elephantiasis in the legs?",
        "answer": "The hallmark symptom of Elephantiasis is massive swelling (lymphedema) of the legs, often causing them to resemble an elephant's foot. Other symptoms include localized skin thickening (pachydermia), hardening of the skin, painful inflammation, and sometimes low-grade fever or chills during acute attacks."
    },
    {
        "question": "How is Elephantiasis caused and transmitted?",
        "answer": "Elephantiasis is caused by three types of parasitic worms: Wuchereria bancrofti, Brugia malayi, and Brugia timori. These parasites are transmitted between humans by infected mosquitoes. The larvae enter the skin and migrate to the lymphatic vessels, where they develop into adult worms and block fluid drainage, leading to severe swelling."
    },
    {
        "question": "Can Elephantiasis be cured or treated?",
        "answer": "While the extreme physical changes can be difficult to reverse, the infection itself is treated with antiparasitic medications like Diethylcarbamazine (DEC), Albendazole, or Ivermectin. For the physical swelling, treatment focuses on 'Limb Care'—strict hygiene, skin care, elevation, and compression exercises to prevent secondary infections and manage lymphedema. In some severe cases, surgery may be considered."
    },
    {
        "question": "Is swelling in the legs always Elephantiasis or can it be something like Lupus?",
        "answer": "Leg swelling (edema) is a common symptom that can indicate many conditions. While Elephantiasis causes extreme, wood-like thickening of the skin, conditions like Systemic Lupus Erythematosus (Lupus), heart failure, or kidney disease can also cause swelling. However, Lupus typically presents with other systemic symptoms like a butterfly rash on the face or joint pain. A medical professional should perform a blood test and physical exam to determine the exact cause."
    }
]

if os.path.exists(FILE_PATH):
    with open(FILE_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    data.extend(new_entries)
    
    with open(FILE_PATH, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)
    
    print(f"Successfully added {len(new_entries)} Elephantiasis entries. Total entries: {len(data)}")
else:
    print("Error: File not found.")
