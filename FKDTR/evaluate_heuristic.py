import pandas as pd
import joblib
import re
from app import clean_text
from sklearn.metrics import confusion_matrix, classification_report

DATA_PATH = r'C:\Users\shrad\FKDTR\fake_reviews_dataset.csv'
VECT_PATH = r'C:\Users\shrad\FKDTR\tfidf_vectorizer.pkl'
SCALER_PATH = r'C:\Users\shrad\FKDTR\feature_scaler.pkl'
MODEL_PATH = r'C:\Users\shrad\FKDTR\review_model.pkl'

print('Loading data...')
df = pd.read_csv(DATA_PATH)
print('Rows:', len(df))
texts = df['text_'].astype(str).tolist()
labels = df['label'].map({'CG':1,'OR':0}).fillna(0).astype(int).tolist()

print('Loading artifacts...')
vect = joblib.load(VECT_PATH)
scaler = joblib.load(SCALER_PATH)
model = joblib.load(MODEL_PATH)

print('Preprocessing texts...')
X_clean = [clean_text(t) for t in texts]
Xv = vect.transform(X_clean)
Xs = scaler.transform(Xv.toarray())

print('Predicting with model...')
probs = model.predict_proba(Xs)[:,1]
preds = (probs > 0.5).astype(int)

cm_model = confusion_matrix(labels, preds)

# Heuristic: percent-sign present in raw text -> override genuine->fake
percent_present = [bool(re.search(r'\d+%|%', t)) for t in texts]

preds_heur = preds.copy()
overrides_idx = []
for i in range(len(preds)):
    if percent_present[i] and preds[i] == 0:
        preds_heur[i] = 1
        overrides_idx.append(i)

cm_heur = confusion_matrix(labels, preds_heur)

print('\nMODEL Confusion Matrix (rows=true [0,1], cols=pred [0,1]):')
print(cm_model)
print('\nHEURISTIC Confusion Matrix:')
print(cm_heur)

print('\nModel CG->OR (false negatives):', cm_model[1,0])
print('Heuristic CG->OR (false negatives):', cm_heur[1,0])
print('Overrides applied (genuine->fake):', len(overrides_idx))

print('\nSample overridden items (up to 10):')
count = 0
for idx in overrides_idx:
    print('idx', idx, 'label', df.loc[idx,'label'], 'pred_before', preds[idx], 'text:', texts[idx][:200])
    count += 1
    if count >= 10:
        break

print('\nDone')
