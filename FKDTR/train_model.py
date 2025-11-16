import pandas as pd
import numpy as np
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler


import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


nltk.download('stopwords')
nltk.download('wordnet')

df = pd.read_csv("fake_reviews_dataset.csv")


stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text_):
    text_ = str(text_).lower() 
    text_ = re.sub(r'<.*?>', '', text_) 
    text_ = re.sub(r'[^a-z\s]', '', text_)  
    tokens = text_.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

df['cleaned_text'] = df['text_'].apply(clean_text)

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['cleaned_text']).toarray()

# Fit a StandardScaler on the TF-IDF features so the app can reuse the same scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)


# The dataset uses 'label' with values 'CG' (computer-generated / fake)
# and 'OR' (original / genuine). Map to binary targets where
# CG -> 1 (fake) and OR -> 0 (genuine).
if 'label' in df.columns:
    y = df['label'].map(lambda v: 1 if str(v).strip().upper() == 'CG' else 0)
else:
    # Fallback: if 'label' is missing, try to infer from 'category' or raise
    raise RuntimeError("Expected 'label' column with CG/OR values in dataset")

print('Label distribution:')
print(y.value_counts())


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate quickly on test set
pred = model.predict(X_test)
print('\nTrain/Test evaluation:')
print('Accuracy:', accuracy_score(y_test, pred))
print('Classification report:\n', classification_report(y_test, pred))


def predict_review(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned]).toarray()
    prediction = model.predict(vector)[0]
    return "Fake Review" if prediction == 1 else "Genuine Review"


predict_review("This product is amazing! Best purchase ever!")

import joblib
joblib.dump(model, "review_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
joblib.dump(scaler, "feature_scaler.pkl")

# Also save again to be safe (idempotent)
joblib.dump(model, "review_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
joblib.dump(scaler, "feature_scaler.pkl")