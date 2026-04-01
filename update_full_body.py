import json
import os

filepath = 'medical_dataset.json'

new_entries = [
    # --- HEART ---
    {"question": "What is Coronary Artery Disease?", "answer": "CAD occurs when the heart's main blood vessels become damaged or diseased, usually due to plaque buildup (atherosclerosis). Signs include chest pain (angina) and shortness of breath."},
    {"question": "What are symptoms of Heart Failure?", "answer": "Symptoms of heart failure include shortness of breath during activity or when lying down, fatigue, weakness, and swelling in the legs, ankles, and feet."},
    {"question": "How to recognize an Arrhythmia?", "answer": "Recognize an arrhythmia by a fluttering in your chest, racing heartbeat (tachycardia), slow heartbeat (bradycardia), chest pain, or shortness of breath."},

    # --- LIVER ---
    {"question": "What are the stages of Liver Cirrhosis?", "answer": "Cirrhosis stages involve initial inflammation, followed by fibrosis (scarring), and finally end-stage cirrhosis where the liver is severely scarred and failing. Symptoms include jaundice and abdominal swelling."},
    {"question": "What are signs of Hepatitis?", "answer": "Hepatitis signs include fever, fatigue, loss of appetite, nausea, vomiting, abdominal pain, dark urine, light-colored stools, and yellowing of the skin (jaundice)."},

    # --- KIDNEY ---
    {"question": "What are symptoms of Chronic Kidney Disease?", "answer": "CKD symptoms include nausea, vomiting, loss of appetite, fatigue, sleep problems, changes in how much you urinate, decreased mental sharpness, muscle cramps, and swelling of feet."},
    {"question": "How do Kidney Stones feel?", "answer": "Kidney stones cause severe, sharp pain in the side and back, below the ribs. Pain may radiate to the lower abdomen and groin, and comes in waves of intensity."},

    # --- BONES/JOINTS ---
    {"question": "What is Osteoporosis?", "answer": "Osteoporosis is a condition where bones become weak and brittle. It often has no symptoms until a fracture occurs, usually in the hip, wrist, or spine."},
    {"question": "How to tell if I have Osteoarthritis?", "answer": "Osteoarthritis is marked by joint pain, stiffness (especially in the morning), loss of flexibility, a grating sensation, and bone spurs around the affected joints."},

    # --- BRAIN/NEURO ---
    {"question": "What are the warning signs of a Stroke?", "answer": "Use B.E. F.A.S.T.: Balance loss, Eyesight changes, Facial drooping, Arm weakness, Speech difficulty, and Time to call emergency services."},
    {"question": "What is Parkinson's disease?", "answer": "Parkinson's is a progressive nervous system disorder affecting movement. Symptoms start with tremors, slowed movement (bradykinesia), rigid muscles, and impaired posture/balance."},
    {"question": "What are signs of early Dementia?", "answer": "Early dementia signs include memory loss that disrupts life, challenges in planning/solving problems, difficulty completing familiar tasks, and confusion with time or place."},

    # --- EYES ---
    {"question": "What are symptoms of Glaucoma?", "answer": "Glaucoma symptoms include patchy blind spots in peripheral vision, tunnel vision, severe headache, eye pain, blurred vision, and halos around lights."},
    {"question": "How to identify a Cataract?", "answer": "Cataracts cause clouded, blurred, or dim vision, difficulty seeing at night, sensitivity to light/glare, and seeing 'halos' around lights."},

    # --- RESPIRATORY ---
    {"question": "What is COPD?", "answer": "COPD is a chronic inflammatory lung disease that causes obstructed airflow. Symptoms include difficulty breathing, cough, mucus production, and wheezing."},
    {"question": "What are symptoms of Tuberculosis?", "answer": "TB symptoms include a persistent cough (lasting 3+ weeks), chest pain, coughing up blood, fatigue, night sweats, chills, fever, and loss of appetite."},

    # --- GENERAL BODY ---
    {"question": "What is Diabetes Type 1 vs Type 2?", "answer": "Type 1 is an autoimmune condition where the body stops making insulin. Type 2 is when the body becomes resistant to insulin, often related to lifestyle factors like weight and diet."},
    {"question": "What are symptoms of Thyroid disorders?", "answer": "Hyperthyroidism (overactive) leads to weight loss and rapid heart rate. Hypothyroidism (underactive) causes fatigue, weight gain, and sensitivity to cold."}
]

if os.path.exists(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    data.extend(new_entries)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)
    print(f"Added {len(new_entries)} entries for all body parts.")
else:
    print("Dataset not found!")
