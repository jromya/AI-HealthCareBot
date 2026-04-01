import os
import numpy as np
import pickle
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model
import json

# Minimal implementation of the prediction logic from Health_App
lemmatizer = WordNetLemmatizer()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'Health_App', 'qa_models')

# Load the brain
model = load_model(os.path.join(MODEL_DIR, 'qa_model.h5'))
with open(os.path.join(MODEL_DIR, 'qa_words.pkl'), 'rb') as f:
    words = pickle.load(f)
with open(os.path.join(MODEL_DIR, 'qa_classes.pkl'), 'rb') as f:
    classes = pickle.load(f)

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

def predict_class(sentence):
    p = bow(sentence, words)
    res = model.predict(np.array([p]))[0]
    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)
    return_list = []
    for r in results:
        return_list.append({"intent": classes[r[0]], "probability": str(r[1])})
    return return_list

# Test Heart
print("--- HEART TEST ---")
heart_sentence = "I have chest pain and shortness of breath"
prediction_heart = predict_class(heart_sentence)
print(f"Query: {heart_sentence}")
print(f"Prediction: {prediction_heart}")

# Test Kidney
print("\n--- KIDNEY TEST ---")
kidney_sentence = "I have severe pain in my side and back, and nausea"
prediction_kidney = predict_class(kidney_sentence)
print(f"Query: {kidney_sentence}")
print(f"Prediction: {prediction_kidney}")
