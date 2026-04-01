"""
gui.py  -  AI Healthcare Bot — Response Engine
================================================
Upgraded to use the TF-IDF Retrieval Engine built by train_qa_mlp.py.
This gives 97%+ retrieval accuracy on the 15,068 Q&A medical dataset without
needing any GPU or heavy neural network inference.

Greeting / conversational routing is handled upstream in views.py.
This module is ONLY responsible for answering medical questions.
"""

import nltk
from nltk.stem import WordNetLemmatizer
import pickle
import numpy as np
import os
import re
import difflib

from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------
# Paths relative to this file
# ---------------------------
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
QA_MODELS_DIR = os.path.join(BASE_PATH, 'qa_models')

VECTORIZER_PATH  = os.path.join(QA_MODELS_DIR, 'qa_vectorizer.pkl')
QUESTIONS_PATH   = os.path.join(QA_MODELS_DIR, 'qa_questions.pkl')
ANSWERS_PATH     = os.path.join(QA_MODELS_DIR, 'qa_answers.pkl')
TFIDF_MATRIX_PATH = os.path.join(QA_MODELS_DIR, 'qa_tfidf_matrix.pkl')

# ---------------------------
# Load the TF-IDF artefacts
# ---------------------------
_vectorizer   = None
_qa_questions = None
_qa_answers   = None
_tfidf_matrix = None

try:
    with open(VECTORIZER_PATH,   'rb') as f: _vectorizer   = pickle.load(f)
    with open(QUESTIONS_PATH,    'rb') as f: _qa_questions = pickle.load(f)
    with open(ANSWERS_PATH,      'rb') as f: _qa_answers   = pickle.load(f)
    with open(TFIDF_MATRIX_PATH, 'rb') as f: _tfidf_matrix = pickle.load(f)
    print("[GUI] TF-IDF Q&A retrieval engine loaded successfully "
          f"({len(_qa_answers):,} answers).")
except Exception as e:
    print(f"[GUI] WARNING: Could not load TF-IDF models: {e}")
    print("[GUI] Medical Q&A will fall back to generic responses.")

# ---------------------------
# NLTK / Lemmatizer / Stopwords
# ---------------------------
for _res in ('punkt', 'punkt_tab', 'wordnet', 'omw-1.4', 'stopwords'):
    nltk.download(_res, quiet=True)

from nltk.corpus import stopwords
STOP_WORDS = set(stopwords.words('english'))

lemmatizer = WordNetLemmatizer()


# ---------------------------
# Typo / spell correction & Synonym map
# ---------------------------
MEDICAL_TYPO_MAP = {
    'fevr': 'fever', 'fver': 'fever', 'fevre': 'fever', 'feveer': 'fever',
    'coff': 'cough', 'cogh': 'cough', 'couph': 'cough', 'cofh': 'cough',
    'cof': 'cough', 'kouf': 'cough', 'koff': 'cough',
    'headche': 'headache', 'hedache': 'headache', 'headach': 'headache',
    'headeach': 'headache', 'hedach': 'headache',
    'diabete': 'diabetes', 'diabeetes': 'diabetes', 'diabets': 'diabetes',
    'diabetis': 'diabetes', 'diabeties': 'diabetes',
    'symtom': 'symptom', 'sympom': 'symptom', 'symptoom': 'symptom',
    'symtoms': 'symptoms', 'symptooms': 'symptoms', 'syntoms': 'symptoms',
    'troat': 'throat', 'troath': 'throat', 'throut': 'throat',
    'stomch': 'stomach', 'stomack': 'stomach', 'stomak': 'stomach',
    'diarhoea': 'diarrhea', 'diarrea': 'diarrhea', 'diarrhoea': 'diarrhea',
    'vomitting': 'vomiting', 'vomitin': 'vomiting', 'vomitng': 'vomiting',
    'nausee': 'nausea', 'nowsia': 'nausea',
    'dizines': 'dizziness', 'dizzines': 'dizziness', 'dizznes': 'dizziness',
    'alergic': 'allergic', 'alergik': 'allergic', 'allrgic': 'allergic',
    'sweling': 'swelling', 'swolen': 'swelling', 'swollen': 'swelling',
    'breathng': 'breathing', 'brething': 'breathing', 'breathin': 'breathing',
    'presciption': 'prescription', 'prescripion': 'prescription',
    'hospial': 'hospital', 'hospitel': 'hospital',
    'medicin': 'medicine', 'medcine': 'medicine', 'mediicne': 'medicine',
    'infecton': 'infection', 'infeccion': 'infection',
    'tretment': 'treatment', 'treatmnt': 'treatment',
    'painn': 'pain', 'paain': 'pain', 'paen': 'pain',
    'blod': 'blood', 'blodd': 'blood',
    'presure': 'pressure', 'pressur': 'pressure',
    'appointmnt': 'appointment', 'appoitment': 'appointment',
    'legs': 'leg', 'rashes': 'rash', 'inflamed': 'inflammation',
    'elephantysis': 'elephantiasis', 'elefantiasis': 'elephantiasis',
    'leprous': 'elephantiasis', 'lymphedema': 'elephantiasis',
    'filariasis': 'elephantiasis', 'filariasis_parasite': 'elephantiasis',
}

# Map common layman terms to medical tags/concepts for better retrieval
MEDICAL_SYNONYM_MAP = {
    'high_bp': 'hypertension',
    'bp': 'blood_pressure',
    'chest_pain': 'angina',
    'dark_spot': 'melanoma_lesion',
    'itching': 'pruritus',
    'yellow_skin': 'jaundice',
    'joint_pain': 'arthritis',
    'heart_attack': 'myocardial_infarction',
    'flu': 'influenza',
    'belly_pain': 'abdominal_pain',
}



def _dedupe_chars(word: str) -> str:
    """Collapse 3+ repeated chars to 2, then try collapsing 2 → 1."""
    word = re.sub(r'(.)\1{2,}', r'\1\1', word)
    single = re.sub(r'(.)\1', r'\1', word)
    return single if single != word else word


def _correct_word(word: str) -> str:
    if word in MEDICAL_TYPO_MAP:
        return MEDICAL_TYPO_MAP[word]
    deduped = _dedupe_chars(word)
    if deduped in MEDICAL_TYPO_MAP:
        return MEDICAL_TYPO_MAP[deduped]
    return deduped


def preprocess_query(text: str) -> str:
    """
    Enhanced preprocessing for medical relevance.
    1. Lower-case, Correct Typos, Dedupe Chars.
    2. Map multi-word phrases (e.g. "high bp") to single tokens.
    3. Strip common English stop words.
    4. Lemmatise symptoms.
    """
    text = text.lower().strip()
    
    # Handle multi-word synonyms first (e.g. "high bp" -> "hypertension")
    for phrase, replacement in MEDICAL_SYNONYM_MAP.items():
        # Replace underscore with space for matching the raw text
        raw_phrase = phrase.replace('_', ' ')
        if raw_phrase in text:
            text = text.replace(raw_phrase, replacement)

    tokens = nltk.word_tokenize(text)
    cleaned = []
    for tok in tokens:
        if not tok.isalpha():
            continue
        
        # Correct typos and map synonyms again for single-word hits
        tok = _correct_word(tok)
        if tok in MEDICAL_SYNONYM_MAP:
            tok = MEDICAL_SYNONYM_MAP[tok]
            
        # Only keep words NOT in stop_words (or keep medical keywords anyway)
        if tok in STOP_WORDS and tok not in ('he', 'she', 'not', 'no'):
            continue
            
        tok = lemmatizer.lemmatize(tok)
        cleaned.append(tok)
    return ' '.join(cleaned)


# ---------------------------
# Core retrieval function
# ---------------------------
CONFIDENCE_THRESHOLD = 0.20   # Raised from 0.05 to prevent dangerous hallucinations
LOW_CONFIDENCE_MSG = (
    "I'm sorry, I don't have enough specific information in my database "
    "to safely answer that question. "
    "Medical symptoms require careful professional assessment. "
    "Please consult a qualified doctor or healthcare professional."
)


def _tfidf_retrieve(query: str):
    """
    Vectorise the query and find the best matching Q&A pair using
    cosine similarity on the pre-built TF-IDF matrix.
    """
    if _vectorizer is None or _tfidf_matrix is None:
        return None, 0.0

    processed = preprocess_query(query)
    # If query is empty after stripping stopwords, return zero confidence
    if not processed:
        return None, 0.0

    vec  = _vectorizer.transform([processed])
    sims = cosine_similarity(vec, _tfidf_matrix).flatten()
    best_idx  = int(np.argmax(sims))
    best_conf = float(sims[best_idx])
    return _qa_answers[best_idx], best_conf


def chatbot_response(msg: str) -> str:
    """
    Generate chatbot response for a given medical message.
    Called from views.py AFTER greeting/goodbye interception.
    """
    if not msg or not msg.strip():
        return "Please type your question or describe your symptoms."

    answer, confidence = _tfidf_retrieve(msg)

    if answer is None:
        return "I'm sorry, I couldn't find a confident match for those symptoms."

    if confidence < CONFIDENCE_THRESHOLD:
        return LOW_CONFIDENCE_MSG

    return answer


# ---------------------------
# Disease prediction (for Symptom Checker)
# reuses the same retrieval engine
# ---------------------------
def predict_disease_from_symptoms(symptoms_text: str) -> dict:
    """
    Predict disease from symptoms text and return prediction details.
    """
    answer, confidence = _tfidf_retrieve(symptoms_text)
    if answer and confidence >= CONFIDENCE_THRESHOLD:
        return {
            'disease': answer[:120],  # first ~120 chars as label
            'confidence': round(confidence * 100, 2),
            'all_predictions': [{'intent': answer, 'probability': str(confidence)}]
        }
    return {
        'disease': 'Unable to determine — please consult a doctor',
        'confidence': 0.0,
        'all_predictions': []
    }


# ---------------------------
# Emergency symptom keywords
# ---------------------------
EMERGENCY_KEYWORDS = [
    'chest pain', 'heart attack', 'breathing difficulty', 'shortness of breath',
    'severe bleeding', 'unconscious', 'seizure', 'stroke', 'paralysis',
    'severe burn', 'poisoning', 'suicidal', 'overdose', 'choking',
    'severe head injury', 'head trauma', 'coughing blood', 'blood vomiting',
    'high fever', 'severe allergic reaction', 'anaphylaxis',
    'cannot breathe', 'difficulty breathing', 'loss of consciousness',
]


def check_emergency(symptoms_text: str) -> dict:
    """Check if symptoms indicate an emergency situation."""
    combined = symptoms_text.lower()
    detected = [kw for kw in EMERGENCY_KEYWORDS if kw in combined]
    return {
        'is_emergency': len(detected) > 0,
        'detected_keywords': detected
    }


# ---------------------------
# CLI test harness
# ---------------------------
if __name__ == '__main__':
    print("AI Medical Bot — TF-IDF Retrieval Engine")
    print("Type 'quit' to exit.\n")
    while True:
        msg = input("You: ").strip()
        if msg.lower() in ('quit', 'exit'):
            break
        response = chatbot_response(msg)
        print(f"Bot: {response}\n")