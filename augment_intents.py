import json
import os

INTENTS_PATH = r"c:\Users\karan\OneDrive\Desktop\AI_HealthCareBot_Website Final\Health_App\intents.json"

new_intent = {
    "tag": "Melanoma",
    "patterns": [
        "dark spot on skin",
        "asymmetric mole",
        "irregular dark patch",
        "black spot on arm",
        "changing skin patch",
        "melanoma symptoms",
        "dark circular spot"
    ],
    "responses": [
        "According to your symptoms you might have Melanoma",
        "You have signs of Melanoma",
        "I suppose you have Melanoma. Please consult a dermatologist immediately."
    ]
}

if os.path.exists(INTENTS_PATH):
    with open(INTENTS_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Check if tag already exists
    exists = False
    for i in data["intents"]:
        if i["tag"] == "Melanoma":
            i["patterns"].extend(new_intent["patterns"])
            exists = True
            break
    
    if not exists:
        data["intents"].append(new_intent)
    
    with open(INTENTS_PATH, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)
    
    print(f"Successfully added/updated Melanoma intent in {INTENTS_PATH}")
else:
    print(f"Error: {INTENTS_PATH} not found.")
