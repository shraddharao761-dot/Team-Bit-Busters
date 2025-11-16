# Team-Bit-Busters
Fake review detector

Summary (one-liner)
This project is a lightweight Flask service that classifies product reviews as Fake (Computer Generated — label CG) or Genuine (Original — label OR) using a TF IDF + StandardScaler + LogisticRegression model, with a few runtime heuristics (percent/discount and genuine-usage phrases) to correct observed edge cases.
Contract (inputs, outputs, success)
•	Input: JSON POST to /predict containing {"text": "<review text>"}.
•	Output: JSON: { "prediction": "<emoji qualifier label (Confidence: X%)>", ["override_reason": "..."] }.
•	Success criteria: returns a prediction without error, and overrides are traceable via override_reason when applied.
Project files & artifacts (where to look)
•	app.py — Flask server and prediction logic; loads artifacts and applies heuristics.
•	train_model.py — training pipeline that fits TF IDF, StandardScaler, and LogisticRegression (maps CG→1, OR→0).
•	eval_model.py / evaluate_heuristic.py — evaluation helpers used during development.
•	test_predict.py / test_heuristics.py — small test clients using Flask test client.
•	fake_reviews_dataset.csv — training / evaluation dataset (columns include label and text_).
•	Saved artifacts (in repo root):
o	tfidf_vectorizer.pkl — fitted TfidfVectorizer (vocabulary & parameters).
o	feature_scaler.pkl — fitted StandardScaler (matches TF IDF dimensionality).
o	review_model.pkl — trained LogisticRegression classifier.
High-level architecture
•	Inference path (app.py):
1.	Receive POST /predict with {"text": "..."}.
2.	Clean text via clean_text() (lowercase, remove HTML, strip non-alpha, remove stopwords, lemmatize/stem).
3.	Vectorize cleaned text with tfidf_vectorizer.
4.	Scale features with feature_scaler.
5.	Predict probabilities with review_model.predict_proba().
6.	Apply runtime heuristics:
	Percent/discount heuristic: check raw text for discount-like percent phrases (e.g., "25% off", "save 50%"); if model predicted genuine, override → fake.
	Genuine-usage heuristic: check raw text for usage/time phrases (e.g., "I've been using", "for 2 years"); if model predicted fake but fake probability < threshold, override → genuine.
7.	Return a human-readable label and optional override_reason.
Preprocessing and features
•	Text cleaning:
o	Lowercasing, HTML stripping.
o	Remove non-letter characters before vectorizer (this strips digits and symbols like '%').
o	Stopword removal and lemmatization/stemming.
•	Vectorization:
o	TF IDF on cleaned tokens; vectorizer saved as .pkl.
•	Scaling:
o	StandardScaler applied to TF IDF array (fitted and saved).
•	Model:
o	LogisticRegression (scikit-learn). Predicts probabilities for classes: [OR (0) genuine, CG (1) fake].
•	Heuristics:
o	Percent/discount override (only on discount context patterns — avoids flipping "100% cotton").
o	Genuine-usage override (flips fake→genuine conservatively when usage phrases are present and model fake_prob < 0.99). Overrides recorded in response.

How the model decides (decision flow)
1.	Model probability: the classifier computes P(fake) and P(genuine). If P(fake) > 0.5 (threshold), model predicts fake.
2.	Heuristic checks (post model):
o	If the raw text contains a percent and discount-like words, and model chose genuine → override to fake (because % information is not in cleaned text).
o	If raw text contains usage/time phrases and the model predicted fake but P(fake) < 0.99 → override to genuine.
3.	The final response carries the label, an emoji, a qualifier based on confidence (<60 Possibly, 60–80 Likely, >80 Very Likely), and optional override_reason.
Why heuristics are needed
•	The TF IDF cleaning step removes punctuation/digits; percent signs like "25%" are lost before vectorization. In training the TF IDF model, those percent signs cannot be learned unless preserved or added as an explicit feature. Heuristics use the raw text to capture these signals at runtime.
•	Some words/phrases (usage/time phrases) are strong indicators of genuine reviews; we implemented a conservative override to correct false positives
Concrete examples (what you can test)
I ran the following checks during development (these are real outputs from the current code):
1.	Example: "I've been using this for 2 years and it still works great."
•	Model raw: fake_prob ≈ 0.929 (model favored fake).
•	Heuristic: recognised usage phrase -> overridden to Genuine.
•	Response:
{
"override_reason": "heuristic: genuine usage phrase",
"prediction": "✅ Very Likely Genuine Review (Original) (Confidence: 92.9%)"
}
2.	Example: "Used for 6 months, very satisfied"
•	Model raw: genuine_prob ≈ 0.957 → prediction Genuine (no override).
3.	Example: "100% cotton sheets - love them"
•	Model raw: fake_prob ≈ 0.648 → prediction Fake. (This shows that "100% cotton" sometimes triggers model signals for fake; we preserved cosmetic percent rules to avoid misclassification of "100% cotton" as discount.)
4.	Example: "25% off sale, best deal!"
•	Model raw: fake_prob ≈ 0.982 → prediction Fake (discount detected; heuristic would also apply).



