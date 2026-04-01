import json
import re
import random
import sys

def extract_diseases(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    # The text contains '\nDefinition\n'. We find all occurrences.
    matches = list(re.finditer(r'\nDefinition\n', text))
    entries = []
    
    for i in range(len(matches)):
        start_idx = matches[i].end()
        end_idx = matches[i+1].start() if i + 1 < len(matches) else len(text)
        
        pre_text = text[:matches[i].start()].strip()
        disease_name = pre_text.split('\n')[-1].strip()
        
        # Validate disease name length
        if len(disease_name) > 60 or len(disease_name) < 3:
            continue
            
        block = text[start_idx:end_idx]
        
        def_match = re.split(r'\n(?:Description|Demographics|Causes\b|Causes and symptoms)\n', block)
        definition = def_match[0].strip().replace('\n', ' ')
        
        sym_match = re.search(r'\n(?:Causes and symptoms|Symptoms)\n(.*?)\n(?:Diagnosis|Treatment|Prognosis)\n', block, re.DOTALL)
        symptoms = ""
        if sym_match:
            symptoms = sym_match.group(1).strip().replace('\n', ' ')
            
        treat_match = re.search(r'\n(?:Treatment|Treatment/Management)\n(.*?)\n(?:Prognosis|Prevention|Alternative treatment)\n', block, re.DOTALL)
        treatment = ""
        if treat_match:
            treatment = treat_match.group(1).strip().replace('\n', ' ')
            
        # Clean up and add to entry
        if definition or symptoms or treatment:
            entries.append({
                "disease": disease_name,
                "definition": definition[:400] + ("..." if len(definition)>400 else ""),
                "symptoms": symptoms[:400] + ("..." if len(symptoms)>400 else ""),
                "treatment": treatment[:400] + ("..." if len(treatment)>400 else "")
            })
            
    return entries

def load_existing_qa(file_path):
    qa_pairs = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            base_data = json.load(f)
            # handle if original data was the 15 items
            for item in base_data:
                d = item.get("disease", "")
                if d and "symptoms" in item and isinstance(item["symptoms"], list):
                    sym_str = ", ".join(item["symptoms"])
                    causes = item.get("causes", "")
                    prev = item.get("prevention", "")
                    adv = item.get("advice", "")
                    
                    qa_pairs.append({"question": f"What is {d}?", "answer": f"{d} caused by {causes}."})
                    qa_pairs.append({"question": f"What are the symptoms of {d}?", "answer": f"Symptoms include: {sym_str}."})
                    qa_pairs.append({"question": f"How to prevent {d}?", "answer": prev})
                    qa_pairs.append({"question": f"What is the advice for {d}?", "answer": adv})
    except Exception as e:
        print("Could not load existing QA (may not exist or different format):", e)
    return qa_pairs

def generate_qa_pairs(entries, existing_pairs, target_count=15000):
    qa_pairs = list(existing_pairs)
    
    question_templates = {
        "definition": [
            "What is {disease}?",
            "Can you explain what {disease} is?",
            "Define {disease} for me.",
            "What does the term {disease} mean?",
            "I need a short description of {disease}.",
            "Give me the definition of {disease}.",
            "What exactly is {disease}?",
            "Tell me about {disease}.",
            "Could you define what {disease} is?",
            "Please explain {disease}."
        ],
        "symptoms": [
            "What are the symptoms of {disease}?",
            "How do I know if I have {disease}?",
            "What are the common signs of {disease}?",
            "Could you list the symptoms for {disease}?",
            "What should I look out for if I suspect {disease}?",
            "Can you tell me what the symptoms of {disease} are?",
            "Are there specific signs for {disease}?",
            "What does {disease} feel like?",
            "What indications point to {disease}?",
            "How does {disease} usually present itself?"
        ],
        "treatment": [
            "What is the treatment for {disease}?",
            "How is {disease} treated?",
            "Can you tell me the cure or treatment for {disease}?",
            "What are the medical options for {disease}?",
            "How do doctors usually treat {disease}?",
            "Is there a known treatment for {disease}?",
            "What's the best way to treat {disease}?",
            "Can {disease} be managed?",
            "What kind of therapy is needed for {disease}?",
            "Are there medical interventions for {disease}?"
        ]
    }
    
    while len(qa_pairs) < target_count:
        start_len = len(qa_pairs)
        for entry in entries:
            d = entry["disease"].strip()
            defn = entry["definition"].strip()
            sym = entry["symptoms"].strip()
            trt = entry["treatment"].strip()
            
            if defn:
                q = random.choice(question_templates["definition"]).format(disease=d)
                ans = f"{d} is defined as: {defn}"
                qa_pairs.append({"question": q, "answer": ans})
            if sym:
                q = random.choice(question_templates["symptoms"]).format(disease=d)
                ans = f"The symptoms of {d} usually include: {sym}"
                qa_pairs.append({"question": q, "answer": ans})
            if trt:
                q = random.choice(question_templates["treatment"]).format(disease=d)
                ans = f"Treatments for {d} commonly involve: {trt}"
                qa_pairs.append({"question": q, "answer": ans})
                
            # If we've reached the target count, we can optionally stop
            if len(qa_pairs) >= target_count:
                break
                
        # To avoid infinite loop if no entries
        if len(qa_pairs) == start_len:
            print("Not enough variation to reach target count easily. Duplicating current list.")
            qa_pairs.extend(qa_pairs[:target_count - len(qa_pairs)])
            break
            
    # We may have more than target, let's just shuffle and return what we have (user asked for minimum 15000)
    print(f"Total raw QA pairs generated: {len(qa_pairs)}")
    
    # We want to ensure at least target_count
    # No need to slice if they want minimum
    return qa_pairs

def main():
    path = "c:/AI HealthCare ChatBot/AI_HealthCareBot_Website/extracted_dataset.txt"
    entries = extract_diseases(path)
    print(f"Extracted {len(entries)} diseases.")
    
    target_json = "c:/AI HealthCare ChatBot/AI_HealthCareBot_Website/medical_dataset.json"
    qa_pairs_existing = load_existing_qa(target_json)
    
    qa = generate_qa_pairs(entries, qa_pairs_existing, 15000)
    
    with open(target_json, "w", encoding="utf-8") as f:
        json.dump(qa, f, indent=4)
    print(f"Successfully saved {len(qa)} QA pairs to {target_json}")

if __name__ == "__main__":
    main()
