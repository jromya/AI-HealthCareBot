"""
train_qa_mlp.py  -  Q&A Medical Bot - TF-IDF Retrieval Engine Builder
======================================================================
WHY THIS APPROACH:
  The original MLP tried to use every unique answer string as a separate
  softmax class (~3930 classes x 15068 samples x 1977 features).
  That creates a ~30-million-parameter output matrix; training takes many
  hours on CPU and still converges poorly.

  Instead we use a RETRIEVAL approach:
    1. TF-IDF vectorise every question.
    2. At query time, compute cosine-similarity between the user query and
       all stored questions, then return the answer of the best match.
  This is instantaneous, highly accurate for medical Q&A, and needs no GPU.

  Saved artefacts (qa_vectorizer.pkl, qa_questions.pkl, qa_answers.pkl,
  qa_tfidf_matrix.pkl) can be loaded directly by the chatbot view.
"""

import json
import pickle
import os
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data (safe - skips if already present)
for _res in ('punkt', 'punkt_tab', 'wordnet', 'omw-1.4'):
    nltk.download(_res, quiet=True)

print("=" * 60)
print("  Q&A Medical Bot - TF-IDF Retrieval Engine Builder")
print("=" * 60)

lemmatizer = WordNetLemmatizer()

# -------------------------------------------------------------------
# 1. Load dataset
# -------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_file_path = os.path.join(BASE_DIR, 'medical_dataset.json')

if not os.path.exists(data_file_path):
    raise FileNotFoundError(
        "Dataset not found: {}\n"
        "Run create_datasets.py first to generate medical_dataset.json".format(data_file_path)
    )

print("\n[1/5] Loading dataset from: {}".format(data_file_path))
with open(data_file_path, "r", encoding="utf-8") as f:
    dataset = json.load(f)

print("      Loaded {:,} Q&A pairs.".format(len(dataset)))

# Extract questions and answers
questions = []
answers   = []

for item in dataset:
    q = str(item.get('question', '')).strip()
    a = str(item.get('answer',   '')).strip()
    if q and a:
        questions.append(q)
        answers.append(a)

print("      Valid pairs after filtering: {:,}".format(len(questions)))

# -------------------------------------------------------------------
# 2. Lemmatise each question for better matching
# -------------------------------------------------------------------
print("\n[2/5] Lemmatising questions ...")

def lemmatise(text: str) -> str:
    tokens = nltk.word_tokenize(text.lower())
    return " ".join(lemmatizer.lemmatize(t) for t in tokens if t.isalpha())

lemmatised_questions: list[str] = [lemmatise(q) for q in questions]
print("      Done. Sample:")
print("        Original : {}".format(questions[0][:70]))
print("        Lemmatised: {}".format(lemmatised_questions[0][:70]))

# -------------------------------------------------------------------
# 3. Build TF-IDF matrix
# -------------------------------------------------------------------
print("\n[3/5] Building TF-IDF vectoriser ...")
vectorizer = TfidfVectorizer(
    ngram_range=(1, 4),   # Increased to 4 to capture phrases like "chest pain on left"
    max_features=25000,   # Slightly expanded vocabulary
    sublinear_tf=True,    # log-normalise term frequencies
    min_df=1,
)
tfidf_matrix = vectorizer.fit_transform(lemmatised_questions)
print("      Vocabulary size : {:,}".format(len(vectorizer.vocabulary_)))
print("      Matrix shape    : {}".format(tfidf_matrix.shape))

# -------------------------------------------------------------------
# 4. Quick accuracy sanity-check
# -------------------------------------------------------------------
print("\n[4/5] Running retrieval accuracy check (sample of 200 questions) ...")
rng = np.random.default_rng(seed=42)
sample_size = min(200, len(questions))
sample_idx = rng.choice(len(questions), size=sample_size, replace=False)
correct: int = 0
for idx in sample_idx:
    i         = int(idx)   # convert NumPy scalar -> plain Python int
    query_vec = vectorizer.transform([lemmatised_questions[i]])
    sims      = cosine_similarity(query_vec, tfidf_matrix).flatten()
    best      = int(np.argmax(sims))
    if answers[best] == answers[i]:
        correct += 1  # type: ignore[operator]

accuracy = correct / sample_size * 100.0  # type: ignore[operator]
print("      Retrieval accuracy on sample: {:.1f}%".format(accuracy))

# -------------------------------------------------------------------
# 5. Save artefacts
# -------------------------------------------------------------------
print("\n[5/5] Saving artefacts ...")
save_dir = os.path.join(BASE_DIR, 'Health_App', 'qa_models')
os.makedirs(save_dir, exist_ok=True)

artefacts = {
    'qa_vectorizer.pkl'   : vectorizer,
    'qa_questions.pkl'    : lemmatised_questions,
    'qa_answers.pkl'      : answers,
    'qa_tfidf_matrix.pkl' : tfidf_matrix,
}

for filename, obj in artefacts.items():
    path = os.path.join(save_dir, filename)
    with open(path, 'wb') as fh:
        pickle.dump(obj, fh)
    size_kb = os.path.getsize(path) / 1024.0
    print("      Saved {:<25s}  ({:,.0f} KB)".format(filename, size_kb))

print("\n" + "=" * 60)
print("  BUILD COMPLETE!")
print("  Artefacts saved to: {}".format(save_dir))
print("=" * 60)

print("""
Usage in your chatbot view:
-------------------------------------------------------------------
from sklearn.metrics.pairwise import cosine_similarity
import pickle, numpy as np, nltk
from nltk.stem import WordNetLemmatizer

_lemmatizer = WordNetLemmatizer()

with open('Health_App/qa_models/qa_vectorizer.pkl','rb') as f:
    vectorizer = pickle.load(f)
with open('Health_App/qa_models/qa_answers.pkl','rb') as f:
    answers = pickle.load(f)
with open('Health_App/qa_models/qa_tfidf_matrix.pkl','rb') as f:
    tfidf_matrix = pickle.load(f)

def get_answer(user_query):
    tokens    = nltk.word_tokenize(user_query.lower())
    lemmatised = ' '.join(_lemmatizer.lemmatize(t) for t in tokens if t.isalpha())
    vec  = vectorizer.transform([lemmatised])
    sims = cosine_similarity(vec, tfidf_matrix).flatten()
    best = int(np.argmax(sims))
    if sims[best] < 0.05:          # confidence threshold
        return "I'm sorry, I don't have information on that topic."
    return answers[best]
-------------------------------------------------------------------
""")
