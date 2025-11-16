# Team-Bit-Busters
Fake review detector

## Summary (one-liner)
This project is a lightweight Flask service that classifies product reviews as Fake (Computer Generated — label CG) or Genuine (Original — label OR) using a TF IDF + StandardScaler + LogisticRegression model, with a few runtime heuristics (percent/discount and genuine-usage phrases) to correct observed edge cases.

---

## Contract (inputs, outputs, success)

• Input: JSON POST to /predict containing  
  `{"text": "<review text>"}`

• Output:  
  `{"prediction": "<emoji qualifier label (Confidence: X%)>", ["override_reason": "..."] }`

• Success criteria: returns a prediction without error, and overrides are traceable via `override_reason` when applied.

---

## Project files & artifacts (where to look)

• **app.py** — Flask server and prediction logic; loads artifacts and applies heuristics.  
• **train_model.py** — training pipeline that fits TF IDF, StandardScaler, and LogisticRegression (maps CG→1, OR→0).  
• **eval_model.py / evaluate_heuristic.py** — evaluation helpers used during development.  
• **test_predict.py / test_heuristics.py** — small test clients using Flask test client.  
• **fake_reviews_dataset.csv** — training / evaluation dataset (columns include label and text_).  

### Saved artifacts (in repo root):
- `tfidf_vectorizer.pkl` — fitted TfidfVectorizer (vocabulary & parameters).  
- `feature_scaler.pkl` — fitted StandardScaler (matches TF IDF dimensionality).  
- `review_model.pkl` — trained LogisticRegression classifier.

---

## High-level architecture

• **Inference path (app.py):**
1. Receive POST /predict with `{"text": "..."}`.  
2. Clean text via `clean_text()` (lowercase, remove HTML, strip non-alpha, remove stopwords, lemmatize/stem).  
3. Vectorize cleaned text with `tfidf_vectorizer`.  
4. Scale features with `feature_scaler`.  
5. Predict probabilities with `review_model.predict_proba()`.  
6. Apply runtime heuristics:  
   - **Percent/discount heuristic:** check raw text for discount-like percent phrases (e.g., "25% off", "save 50%"); if model predicted genuine → override to fake.  
   - **Genuine-usage heuristic:** check raw text for usage/time phrases (e.g., "I've been using", "for 2 years"); if model predicted fake but fake probability < threshold → override to genuine.  
7. Return a human-readable label and optional `override_reason`.

---

## Preprocessing and features

• **Text cleaning:**  
  - Lowercasing  
  - HTML stripping  
  - Remove non-letter characters before vectorizer (this strips digits and symbols like '%')  
  - Stopword removal and lemmatization/stemming  

• **Vectorization:**  
  - TF IDF on cleaned tokens; vectorizer saved as `.pkl`  

• **Scaling:**  
  - StandardScaler applied to TF IDF array (fitted and saved)  

• **Model:**  
  - LogisticRegression (scikit-learn)  
  - Predicts probabilities for classes:  
    - OR (0) genuine  
    - CG (1) fake  

• **Heuristics:**  
  - Percent/discount override (only on discount context patterns — avoids flipping "100% cotton")  
  - Genuine-usage override (flips fake→genuine conservatively when usage phrases are present and model fake_prob < 0.99). Overrides recorded in response.

---

## How the model decides (decision flow)

1. **Model probability:** the classifier computes P(fake) and P(genuine).  
   - If `P(fake) > 0.5` → model predicts **fake**.  

2. **Heuristic checks (post model):**  
   - If raw text contains a percent and discount-like words, and model chose genuine → override to fake (because % information is removed in text cleaning).  
   - If raw text contains usage/time phrases and the model predicted fake but `P(fake) < 0.99` → override to genuine.  

3. **Final response includes:**  
   - Label  
   - Emoji  
   - Qualifier based on confidence:  
     - <60 → Possibly  
     - 60–80 → Likely  
     - >80 → Very Likely  
   - Optional `override_reason`.

---

## Why heuristics are needed

• The TF IDF cleaning step removes punctuation/digits; percent signs like "25%" are lost before vectorization. Because of this, the model cannot learn discount patterns unless digits are preserved. Heuristics detect these signals from raw text at runtime.  

• Usage/time phrases strongly indicate genuine reviews; the classifier sometimes mislabels these as fake, so a conservative override fixes these false positives.

---

## Concrete examples (what you can test)

I ran the following checks during development (these are real outputs from the current code):

---

### 1. Example: `"I've been using this for 2 years and it still works great."`
• Model raw: fake_prob ≈ **0.929** (model favored fake).  
• Heuristic: recognised usage phrase → **overridden to Genuine**.  
• Response:
```json
{
  "override_reason": "heuristic: genuine usage phrase",
  "prediction": "✅ Very Likely Genuine Review (Original) (Confidence: 92.9%)"
}

