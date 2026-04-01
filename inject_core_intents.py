import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DS_PATH = os.path.join(BASE_DIR, 'medical_dataset.json')

def main():
    with open(DS_PATH, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    print(f"Original dataset size: {len(dataset)}")

    # Define our custom intents and their exact answers
    custom_intents = {
        "Fever": {
            "questions": ["I have a fever", "fever", "What is fever?", "fever symptoms", "I feel hot", "my temperature is high", "how to treat a fever", "fever medicine"],
            "answer": "A fever is a temporary increase in your body temperature, often due to an illness. Symptoms include sweating, chills, muscle aches, and weakness. Treatment usually involves rest, staying hydrated, and taking over-the-counter medications like acetaminophen or ibuprofen. If the fever is very high or persists for several days, consult a physician."
        },
        "Cough": {
            "questions": ["I have a cough", "cough", "coughing badly", "dry cough", "wet cough", "how to cure a cough", "cough syrup"],
            "answer": "A cough is your body's way of responding to irritants in your throat or airways. It can be dry or produce mucus (wet cough). Common causes include colds, allergies, or infections. Staying hydrated, using lozenges, and taking honey can help soothe a cough. If it lasts more than a few weeks or contains blood, please see a doctor immediately."
        },
        "Common Cold": {
            "questions": ["I have a cold", "common cold", "my nose is running", "cold symptoms", "running nose", "stuffy nose", "sneezing", "how to treat a cold"],
            "answer": "The common cold is a viral infection of your nose and throat. Symptoms include a runny or stuffy nose, sore throat, cough, congestion, and mild body aches. There is no cure for a cold, but you can manage symptoms with plenty of rest, warm fluids, saltwater gargles, and over-the-counter cold medications."
        },
        "Headache": {
            "questions": ["I have a headache", "headache", "my head hurts", "migraine", "severe headache", "how to relieve a headache", "head pain"],
            "answer": "A headache is pain in any region of the head. It can be caused by stress, dehydration, lack of sleep, or eye strain. For tension headaches, resting in a quiet, dark room, drinking water, and taking medications like ibuprofen or paracetamol can help. If the headache is sudden and exceptionally severe, seek emergency medical care."
        },
        "Stomach Ache": {
            "questions": ["I have a stomach ache", "stomach ache", "my tummy hurts", "abdominal pain", "stomach pain", "cramps in my stomach"],
            "answer": "Stomach aches or abdominal pain can result from indigestion, gas, food poisoning, or stomach viruses. Eating bland foods (like crackers or toast), staying hydrated with clear fluids, and avoiding spicy or fatty foods can help. If the pain is severe, accompanied by persistent vomiting, or localized to the lower right abdomen, consult a doctor immediately."
        },
        "Flu": {
            "questions": ["I have the flu", "flu", "influenza", "flu symptoms", "does flu cause fever?", "flu medicine"],
            "answer": "Influenza (flu) is a viral infection that attacks your respiratory system. Symptoms often appear suddenly and include fever, chills, muscle aches, cough, congestion, and extreme fatigue. Rest and hydration are crucial. Antiviral drugs can be prescribed if caught early. Please get plenty of sleep and avoid contact with others to prevent spreading the virus."
        }
    }

    added = 0
    # Create QA pairs
    for disease, data in custom_intents.items():
        ans = data['answer']
        for q in data["questions"]:
            # Check if this exact question-answer pair is already in the dataset to prevent duplicates
            if not any(item['question'].lower() == q.lower() and item['answer'] == ans for item in dataset):
                dataset.append({"question": q, "answer": ans})
                added += 1

    print(f"Added {added} new tailored intent questions.")
    print(f"New dataset size: {len(dataset)}")

    with open(DS_PATH, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=4)
        
if __name__ == "__main__":
    main()
