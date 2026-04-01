import json
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import nltk
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

# Load paths
model_path = 'c:/AI HealthCare ChatBot/AI_HealthCareBot_Website/Health_App/qa_models/qa_model.h5'
words_path = 'c:/AI HealthCare ChatBot/AI_HealthCareBot_Website/Health_App/qa_models/qa_words.pkl'
classes_path = 'c:/AI HealthCare ChatBot/AI_HealthCareBot_Website/Health_App/qa_models/qa_classes.pkl'
dataset_path = 'c:/AI HealthCare ChatBot/AI_HealthCareBot_Website/medical_dataset.json'

print("Loading model and artifacts...")
model = load_model(model_path)
words = pickle.load(open(words_path, 'rb'))
classes = pickle.load(open(classes_path, 'rb'))

with open(dataset_path, "r", encoding="utf-8") as f:
    dataset = json.load(f)

# Helper function
def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
    return sentence_words

def bow(sentence, words):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s:
                bag[i] = 1
    return np.array(bag)

print(f"Total entries to evaluate: {len(dataset)}")

correct = 0
total = min(2000, len(dataset)) # Evaluate 2,000 samples randomly to save time
np.random.shuffle(dataset)
eval_data = dataset[:total]

print(f"Evaluating accuracy on {total} randomly sampled questions from dataset...")

for item in eval_data:
    question = item['question']
    actual_answer = item['answer']
    
    # Predict
    p = bow(question, words)
    res = model.predict(np.array([p]), verbose=0)[0]
    
    # Get highest prob
    predicted_idx = np.argmax(res)
    predicted_class = classes[predicted_idx]
    
    if predicted_class == actual_answer:
        correct += 1

accuracy = (correct / total) * 100
print(f"\n====================================")
print(f"EVALUATION RESULTS")
print(f"Model: Multi-Layer Perceptron (MLP)")
print(f"Total Samples Tested: {total}")
print(f"Correct Predictions: {correct}")
print(f"Final Model Accuracy: {accuracy:.2f}%")
print(f"====================================\n")
