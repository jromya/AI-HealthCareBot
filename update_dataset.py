import json
import os

filepath = 'medical_dataset.json'

new_entries = [
    {
        "question": "What are the symptoms of a Brain Tumor?",
        "answer": "Common symptoms of a brain tumor include new or increasingly severe headaches, seizures, unexplained nausea or vomiting, vision problems (blurred vision, double vision), loss of sensation or movement in an arm or leg, balance difficulty, speech difficulties, and personality or behavior changes."
    },
    {
        "question": "How are Brain Tumors treated?",
        "answer": "Treatment for brain tumors depends on the type, size, and location. Common treatments include surgery to remove the tumor, radiation therapy (using high-energy beams to kill tumor cells), and chemotherapy (using drugs to kill cancer cells)."
    },
    {
        "question": "What is Glaucoma and its symptoms?",
        "answer": "Glaucoma is a group of eye conditions that damage the optic nerve, often due to abnormally high pressure. Symptoms can include patchy blind spots in your side or central vision, severe headache, eye pain, nausea, blurred vision, and seeing halos around lights."
    },
    {
        "question": "What are the common eye diseases related to diabetes?",
        "answer": "Diabetic eye disease includes diabetic retinopathy (damage to blood vessels in the retina), diabetic macular edema (swelling in the retina), glaucoma, and cataracts. These can lead to severe vision loss or blindness if untreated."
    },
    {
        "question": "What are the symptoms of a Bone Fracture?",
        "answer": "Symptoms of a bone fracture include immediate, sharp pain, swelling, bruising, and tenderness around the injury. You may also notice a deformity in the limb, the inability to bear weight, or a grinding sensation (crepitus)."
    },
    {
        "question": "How to tell if an eye has a Cataract?",
        "answer": "Cataracts cause your vision to become cloudy or blurry, similar to looking through a frosty window. Other signs include faded colors, increased sensitivity to glare/light, and difficulty with night vision."
    }
]

if os.path.exists(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    data.extend(new_entries)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)
    print(f"Successfully added {len(new_entries)} new entries to {filepath}")
else:
    print(f"File {filepath} not found.")
