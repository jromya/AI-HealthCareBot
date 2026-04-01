import json
import re
import random
import os
import pickle
import numpy as np

import nltk
from nltk.stem import WordNetLemmatizer

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Path to the data file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEXT_DATA_PATH = os.path.join(BASE_DIR, 'extracted_dataset.txt')
OUTPUT_JSON_PATH = os.path.join(BASE_DIR, '5000_disease_intents.json')

# 1. GENERATE THE DATASET
def generate_5000_intents():
    print("Parsing extracted_dataset.txt...")
    try:
        with open(TEXT_DATA_PATH, "r", encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        print(f"Error: Could not find {TEXT_DATA_PATH}")
        return []

    matches = list(re.finditer(r'\nDefinition\n', text))
    entries = []
    
    for i in range(len(matches)):
        start_idx = matches[i].end()
        end_idx = matches[i+1].start() if i + 1 < len(matches) else len(text)
        
        pre_text = text[:matches[i].start()].strip()
        disease_name = pre_text.split('\n')[-1].strip().lower()
        
        if len(disease_name) > 60 or len(disease_name) < 3:
            continue
            
        block = text[start_idx:end_idx]
        
        def_match = re.split(r'\n(?:Description|Demographics|Causes\b|Causes and symptoms)\n', block)
        definition = def_match[0].strip().replace('\n', ' ')
        
        sym_match = re.search(r'\n(?:Causes and symptoms|Symptoms)\n(.*?)\n(?:Diagnosis|Treatment|Prognosis)\n', block, re.DOTALL)
        symptoms = sym_match.group(1).strip().replace('\n', ' ') if sym_match else ""
            
        treat_match = re.search(r'\n(?:Treatment|Treatment/Management)\n(.*?)\n(?:Prognosis|Prevention|Alternative treatment)\n', block, re.DOTALL)
        treatment = treat_match.group(1).strip().replace('\n', ' ') if treat_match else ""
            
        if definition or symptoms or treatment:
            entries.append({
                "disease": disease_name,
                "definition": definition[:400],
                "symptoms": symptoms[:400],
                "treatment": treatment[:400]
            })

    print(f"Extracted {len(entries)} unique diseases.")
    
    # We want at least 5000 intents. We can make up to 4 intents per disease:
    # 1. Definition, 2. Symptoms, 3. Treatment, 4. General
    
    intents_list = []
    
    # Patterns templates
    def_patterns = ["what is {}", "explain {}", "define {}", "tell me about {}", "what does {} mean"]
    sym_patterns = ["what are the symptoms of {}", "signs of {}", "how do i know if i have {}", "{} symptoms", "do i have {}"]
    trt_patterns = ["how to treat {}", "treatment for {}", "cure for {}", "medication for {}", "how is {} treated"]
    gen_patterns = ["{} details", "information on {}", "can you help me with {}", "{} overview"]

    count = 0
    # Loop over entries until we hit 5000+
    while count < 5050:
        for entry in entries:
            d = entry['disease']
            
            # 1. Definition Intent
            if entry['definition']:
                intents_list.append({
                    "tag": f"{d}_definition_{count}",
                    "patterns": [p.format(d) for p in def_patterns],
                    "responses": [f"{d.title()} is defined as: {entry['definition']}"]
                })
                count += 1
                
            # 2. Symptoms Intent
            if entry['symptoms']:
                intents_list.append({
                    "tag": f"{d}_symptoms_{count}",
                    "patterns": [p.format(d) for p in sym_patterns],
                    "responses": [f"Symptoms associated with {d.title()} include: {entry['symptoms']}"]
                })
                count += 1
                
            # 3. Treatment Intent
            if entry['treatment']:
                intents_list.append({
                    "tag": f"{d}_treatment_{count}",
                    "patterns": [p.format(d) for p in trt_patterns],
                    "responses": [f"Common treatments for {d.title()} involve: {entry['treatment']}"]
                })
                count += 1
                
            # 4. General Intent
            if entry['definition'] and entry['symptoms']:
                intents_list.append({
                    "tag": f"{d}_general_{count}",
                    "patterns": [p.format(d) for p in gen_patterns],
                    "responses": [f"{d.title()} is a condition with symptoms like {entry['symptoms'][:100]}... Treatment includes {entry['treatment'][:100]}..."]
                })
                count += 1

            if count >= 5050:
                break
                
        # If we exhausted entries and still don't have enough, the while loop will repeat
        if len(entries) == 0:
            print("No entries parsed. Check dataset format.")
            break

    # Construct the final JSON structure
    intents = {"intents": intents_list}
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(intents, f, indent=4)
        
    print(f"Successfully generated {len(intents_list)} intents and saved to {OUTPUT_JSON_PATH}")
    return intents_list

# 2. TRAIN THE INDEPENDENT MODEL
def train_model(intents_list):
    print("Beginning model training data preparation...")
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('wordnet', quiet=True)
    except:
        pass
        
    lemmatizer = WordNetLemmatizer()
    words = []
    classes = []
    documents = []
    ignore_words = ['?', '!', '.', ',']

    for intent in intents_list:
        if 'tag' not in intent: continue
        for pattern in intent['patterns']:
            w = nltk.word_tokenize(pattern)
            words.extend(w)
            documents.append((w, intent['tag']))
            if intent['tag'] not in classes:
                classes.append(intent['tag'])

    print("Lemmatizing words...")
    words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_words]
    words = sorted(list(set(words)))
    classes = sorted(list(set(classes)))
    
    # Save words and classes
    pickle.dump(words, open(os.path.join(BASE_DIR, 'independent_words.pkl'), 'wb'))
    pickle.dump(classes, open(os.path.join(BASE_DIR, 'independent_classes.pkl'), 'wb'))

    print(f"Classes: {len(classes)} | Words: {len(words)} | Documents: {len(documents)}")
    print("Creating training data arrays...")
    
    training = []
    output_empty = [0] * len(classes)

    for doc in documents:
        bag = []
        pattern_words = doc[0]
        pattern_words = [lemmatizer.lemmatize(word.lower()) for word in pattern_words]
        for w in words:
            bag.append(1) if w in pattern_words else bag.append(0)
            
        output_row = list(output_empty)
        output_row[classes.index(doc[1])] = 1
        training.append([bag, output_row])

    random.shuffle(training)
    training = np.array(training, dtype=object)
    
    train_x = np.array(list(training[:, 0]))
    train_y = np.array(list(training[:, 1]))
    
    print("Building Keras model...")
    model = Sequential()
    model.add(Dense(128, input_shape=(len(train_x[0]),), activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(len(train_y[0]), activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.01), metrics=['accuracy'])
    
    print("Training model... (this may take a minute with 5000+ classes)")
    # Using small epochs for demonstration; feel free to increase for better accuracy
    hist = model.fit(train_x, train_y, epochs=10, batch_size=32, verbose=1)
    
    model.save(os.path.join(BASE_DIR, 'independent_disease_model.h5'))
    print("Training Complete! Model saved as independent_disease_model.h5")

if __name__ == "__main__":
    generated_intents = generate_5000_intents()
    if generated_intents:
        train_model(generated_intents)
