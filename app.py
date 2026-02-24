#!/usr/bin/env python3

"""
SMS Spam Classifier FastAPI Application
Provides REST API for spam classification with top token explanations
"""

import os
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Dict

# Load models at startup
vectorizer = None
model = None
feature_names = None

def load_models():
    """Load the trained models and vectorizer"""
    global vectorizer, model, feature_names
    try:
        vectorizer = joblib.load('model/vectorizer.pkl')
        model = joblib.load('model/model.pkl')
        feature_names = joblib.load('model/feature_names.pkl')
        print("Models loaded successfully!")
        print(f"Vectorizer vocabulary size: {len(feature_names)}")
    except Exception as e:
        print(f"Error loading models: {e}")
        print("Please run 'python train.py' first to create the models.")
        raise

# Initialize FastAPI app
app = FastAPI(title="SMS Spam Classifier", version="1.0.0")

# Add CORS middleware for local HTML access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Pydantic models
class PredictionRequest(BaseModel):
    text: str

class TokenWeight(BaseModel):
    token: str
    weight: float

class PredictionResponse(BaseModel):
    label: str
    probability: float
    top_tokens: List[TokenWeight]

def get_top_tokens(text: str, prediction_label: str, top_k: int = 5) -> List[Dict]:
    """
    Get top contributing tokens for the prediction using linear model coefficients
    """
    if not vectorizer or not model or feature_names is None:
        return []
    
    # Transform the text to TF-IDF vector
    text_vec = vectorizer.transform([text])
    
    # Get the feature weights (coefficients)
    # For binary classification, coef_ is shape (1, n_features)
    coefficients = model.coef_[0]
    
    # Get non-zero features in the text
    feature_indices = text_vec.nonzero()[1]
    feature_values = text_vec.data
    
    # Calculate contributions: weight * tfidf_value
    contributions = []
    for idx, tfidf_val in zip(feature_indices, feature_values):
        token = feature_names[idx]
        coef = coefficients[idx]
        contribution = coef * tfidf_val
        contributions.append({
            'token': token,
            'weight': float(contribution),
            'coefficient': float(coef),
            'tfidf': float(tfidf_val)
        })
    
    # Sort contributions
    if prediction_label == 'spam':
        # For spam, we want the highest positive contributions
        contributions.sort(key=lambda x: x['weight'], reverse=True)
    else:
        # For ham, we want the most negative contributions (towards ham)
        contributions.sort(key=lambda x: x['weight'])
    
    # Return top k tokens with their weights
    top_tokens = []
    for contrib in contributions[:top_k]:
        top_tokens.append({
            'token': contrib['token'],
            'weight': contrib['weight']
        })
    
    return top_tokens

@app.on_event("startup")
async def startup_event():
    """Load models when the app starts"""
    load_models()

@app.get("/")
async def root():
    """Serve the HTML UI at root"""
    return FileResponse("static/index.html")

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict if an SMS is spam or ham with token-level explanations
    """
    if not model or not vectorizer:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        # Transform text and predict
        text_vec = vectorizer.transform([text])
        prediction = model.predict(text_vec)[0]
        probabilities = model.predict_proba(text_vec)[0]
        
        # Get probability for predicted class
        class_names = model.classes_
        pred_idx = np.where(class_names == prediction)[0][0]
        probability = float(probabilities[pred_idx])
        
        # Get top contributing tokens
        top_tokens = get_top_tokens(text, prediction)
        
        return PredictionResponse(
            label=prediction,
            probability=probability,
            top_tokens=[TokenWeight(token=t['token'], weight=t['weight']) for t in top_tokens]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": model is not None and vectorizer is not None,
        "feature_count": len(feature_names) if feature_names is not None else 0
    }

# Serve the HTML UI at the root path
@app.get("/ui")
async def serve_ui():
    """Serve the HTML UI"""
    return FileResponse("static/index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)