from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import re

# Initialize FastAPI
app = FastAPI(title="Ticket Classifier API")

# 1. Load the model and vectorizer
try:
    model = joblib.load('priority_rf_model.pkl')
    tfidf = joblib.load('tfidf_vectorizer.pkl')
except FileNotFoundError:
    print("Error: Model files not found. Ensure .pkl files are in the same directory.")

# 2. Request Schema
class TicketRequest(BaseModel):
    text: str

# 3. Preprocessing logic (Identical to your training script)
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@app.get("/")
def home():
    return {"status": "API is online"}

@app.post("/predict")
async def predict_ticket(request: TicketRequest):
    if not request.text:
        raise HTTPException(status_code=400, detail="No text provided")
    
    # PROBLEM: The model expects [Subject + Type + Description]
    # FIX: We wrap the input text to mimic that structure
    # Since we don't know the type yet, we provide the text as the 'context'
    synthetic_combined_text = f"Query {request.text} {request.text}" 
    
    # Preprocess
    cleaned = clean_text(synthetic_combined_text)
    
    # Vectorize
    vectorized = tfidf.transform([cleaned])
    
    # Predict
    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)
    confidence = float(max(probabilities[0]))

    return {
        "category": prediction,
        "confidence": f"{confidence:.2%}",
        "processed_text": cleaned
    }