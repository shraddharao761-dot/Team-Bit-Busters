from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from fastapi.middleware.cors import CORSMiddleware

nltk.download('stopwords')
nltk.download('wordnet')


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("review_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


class ReviewInput(BaseModel):
    text: str


stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)


@app.post("/predict")
def predict_review(input: ReviewInput):
    cleaned = clean_text(input.text)
    vector = vectorizer.transform([cleaned]).toarray()
    prediction = model.predict(vector)[0]
    return {"prediction": "Fake Review" if prediction == 1 else "Genuine Review"}