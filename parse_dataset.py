import json
import re

import os
out_path = os.path.join(os.path.dirname(__file__), "extracted_dataset.txt")
intents_path = os.path.join(os.path.dirname(__file__), "Health_App", "intents.json")
with open(out_path, "r", encoding="utf-8") as f:
    text = f.read()

# We will look for sequences like:
# \nDisease Name\nDefinition\n
# and extract the text up to "Causes and symptoms" or "Description"
# then extract "Causes and symptoms" until "Diagnosis" or "Treatment"

print("Finding definitions and symptoms...")
# Let's use a regex to find all "Definition" headings, then walk backwards to find the disease name
matches = list(re.finditer(r'\nDefinition\n', text))
print(f"Found {len(matches)} 'Definition' headings.")

entries = []
for i in range(len(matches)):
    start_idx = matches[i].end()
    end_idx = matches[i+1].start() if i + 1 < len(matches) else len(text)
    
    # The disease name is the line right before \nDefinition\n
    pre_text = text[:matches[i].start()].strip()
    disease_name = pre_text.split('\n')[-1].strip()
    
    # If the disease name is too long or empty, skip
    if len(disease_name) > 60 or len(disease_name) < 3:
        continue
        
    block = text[start_idx:end_idx]
    
    # Try to extract the definition text (up to the next heading like Description, Demographics, or Causes)
    def_match = re.split(r'\n(?:Description|Demographics|Causes\b|Causes and symptoms)\n', block)
    definition = def_match[0].strip().replace('\n', ' ')
    if len(definition) > 300: definition = definition[:300] + "..."
    
    # Try to extract symptoms
    sym_match = re.search(r'\n(?:Causes and symptoms|Symptoms)\n(.*?)\n(?:Diagnosis|Treatment|Prognosis)\n', block, re.DOTALL)
    symptoms = ""
    if sym_match:
        symptoms = sym_match.group(1).strip().replace('\n', ' ')
        
    if symptoms and definition:
        entries.append({
            "disease": disease_name,
            "definition": definition,
            "symptoms": symptoms
        })

print(f"Extracted {len(entries)} full disease entries with symptoms.")

# Append to JSON
try:
    with open(intents_path, "r", encoding="utf-8") as f:
        existing_data = json.load(f)
except Exception:
    existing_data = {"intents": []}

existing_tags = {i["tag"].lower() for i in existing_data["intents"]}
added = 0

for e in entries:
    d_name = e["disease"].title()
    if d_name.lower() in existing_tags:
        continue
        
    # Extract comma-separated keywords from symptoms block as patterns
    # Just grab words bigger than 4 chars or simple phrases
    symptoms_text = e["symptoms"]
    words = [w.strip(".,;:()") for w in symptoms_text.split()]
    patterns = list(set([w.lower() for w in words if len(w) > 4]))[:15] # up to 15 keywords
    
    if len(patterns) < 3:
        continue
        
    new_intent = {
        "tag": d_name,
        "patterns": patterns,
        "responses": [
            f"According to your symptoms, this might be related to {d_name}.",
            e["definition"],
            f"You might have {d_name}. Please consult a doctor for a proper diagnosis."
        ]
    }
    existing_data["intents"].append(new_intent)
    added += 1

print(f"Added {added} new intents to JSON.")

if added > 0:
    with open(intents_path, "w", encoding="utf-8") as f:
        json.dump(existing_data, f, indent=4)
    print("intents.json saved!")
