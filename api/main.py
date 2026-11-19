from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_URL = "https://huggingface.co/prsubedi/solar-nlp-classifier"

app = FastAPI(title="Space Science Abstract Classifier", version="2.0.0")


class TextInput(BaseModel):
    text: str


@app.get("/")
def root():
    return {"message": "Space Science Abstract Classifier service is running", "model": MODEL_URL}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify")
def classify(data: TextInput):
    raise HTTPException(
        status_code=501,
        detail=f"Inference is not hosted on this service. Load the model from {MODEL_URL}",
    )
