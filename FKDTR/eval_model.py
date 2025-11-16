import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import joblib
from sklearn.metrics import classification_report, confusion_matrix

# load artifacts
model = joblib.load('review_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')
scaler = joblib.load('feature_scaler.pkl')

# simple cleaning to match training
stop_words = set()
try:
    stop_words = set(stopwords.words('english'))
except Exception:
    pass
lemmatizer = None
try:
    lemmatizer = WordNetLemmatizer()
except Exception:
    lemmatizer = None

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    out = []
    for w in tokens:
        if w in stop_words:
            continue
        try:
            if lemmatizer:
                out.append(lemmatizer.lemmatize(w))
            else:
                out.append(w)
        except Exception:
            out.append(w)
    return ' '.join(out)

# load dataset
df = pd.read_csv('fake_reviews_dataset.csv')
if 'label' not in df.columns:
    raise SystemExit("Dataset missing 'label' column")

# map labels
y_true = df['label'].map(lambda v: 1 if str(v).strip().upper() == 'CG' else 0)

# prepare texts
texts = df['text_'].fillna('').astype(str).tolist()
cleaned = [clean_text(t) for t in texts]

# vectorize, scale, predict
X = vectorizer.transform(cleaned)
Xs = scaler.transform(X.toarray())
proba = model.predict_proba(Xs)
y_pred = model.predict(Xs)

print('\nClassification report:')
print(classification_report(y_true, y_pred, target_names=['OR (genuine)','CG (fake)']))
print('\nConfusion matrix (rows=true, cols=pred):')
print(confusion_matrix(y_true, y_pred))

# show some CG (fake) reviews predicted as OR (genuine)
mis_idx = [i for i,(yt,yp) in enumerate(zip(y_true, y_pred)) if yt==1 and yp==0]
print(f"\nTotal CG (fake) examples: {int((y_true==1).sum())}")
print(f"Misclassified CG->OR count: {len(mis_idx)}\n")

for i in mis_idx[:20]:
    print('----')
    print('Index:', i)
    print('Text:', df.loc[i,'text_'][:400])
    print('Pred prob fake:', round(float(proba[i][1]),4), 'pred:', y_pred[i])

print('\nDone')
