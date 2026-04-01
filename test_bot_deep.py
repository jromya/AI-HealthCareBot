import os
import numpy as np
import pickle
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model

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

def test_sentence(sentence):
    p = bow(sentence, words)
    res = model.predict(np.array([p]))[0]
    top_indices = res.argsort()[-5:][::-1]
    print(f"\nQuery: {sentence}")
    for i in top_indices:
        print(f" - {classes[i]}: {res[i]:.4f}")

print("--- HEART TEST ---")
test_sentence("I have chest pain and shortness of breath")

print("\n--- KIDNEY TEST ---")
test_sentence("I have severe pain in my side and back, and nausea")

print("\n--- LIVER TEST ---")
test_sentence("Why does my skin look yellow and my eyes are jaundice?")
