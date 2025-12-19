import joblib
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os

print("✅ predict.py loaded, model initialized")

# ===============================
# PATH SETUP
# ===============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")

# ===============================
# LOAD SAVED ASSETS (GLOBAL)
# ===============================
vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
remedy_embeddings = joblib.load(os.path.join(MODEL_DIR, "remedy_embeddings.pkl"))
df = pd.read_pickle(os.path.join(MODEL_DIR, "remedy_data.pkl"))

# ===============================
# LOAD SENTENCE TRANSFORMER
# ===============================
model = SentenceTransformer(
    os.path.join(MODEL_DIR, "sentence_transformer_model")
)

# ===============================
# PREDICTION FUNCTION
# ===============================
def predict(symptoms: str):

    if not symptoms or symptoms.strip() == "":
        return {"error": "Symptoms input is empty"}

    symptoms = symptoms.lower().strip()

    # 🔥 QUERY EXPANSION
    if "fever" in symptoms:
        symptoms += " weakness tiredness immunity cold"

    if "cold" in symptoms:
        symptoms += " cough sore throat runny nose"

    if "cough" in symptoms:
        symptoms += " chest irritation throat pain"

    if "stomach" in symptoms or "digestion" in symptoms:
        symptoms += " bloating acidity indigestion"

    # Encode input
    query_embedding = model.encode([symptoms])

    # Similarity calculation
    scores = cosine_similarity(query_embedding, remedy_embeddings)[0]

    # Work on copy (important)
    temp_df = df.copy()
    temp_df["confidence_score"] = scores

    top = temp_df.sort_values("confidence_score", ascending=False).iloc[0]

    result = {
        "remedy": top["title"],
        "confidence_score": round(float(top["confidence_score"]), 2),
        "match_level": top["match_level"]
    }

    if top["confidence_score"] < 0.45:
        result["warning"] = "Low confidence. Please consult a physician."

    return result
