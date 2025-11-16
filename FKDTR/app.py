from flask import Flask, request, jsonify, send_from_directory
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
import traceback  # For better error logging

# Ensure necessary NLTK data is present. This may download on first run.
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

app = Flask(__name__, static_folder='.', static_url_path='')

# Load model and preprocessing tools from workspace files
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'review_model.pkl')
VECT_PATH = os.path.join(os.path.dirname(__file__), 'tfidf_vectorizer.pkl')
SCALER_PATH = os.path.join(os.path.dirname(__file__), 'feature_scaler.pkl')

print("\nLoading model components...")
try:
    print(f"Loading model from {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    print("✓ Model loaded successfully")
    
    print(f"Loading vectorizer from {VECT_PATH}")
    vectorizer = joblib.load(VECT_PATH)
    print("✓ Vectorizer loaded successfully")
    
    print(f"Loading scaler from {SCALER_PATH}")
    scaler = joblib.load(SCALER_PATH)
    print("✓ Scaler loaded successfully")
except FileNotFoundError as e:
    print(f"Error: Could not find required model file: {e}")
    raise
except Exception as e:
    print(f"Error loading model components: {e}")
    print(traceback.format_exc())
    raise

# Threshold for classification (0.5 is balanced since we've corrected the labels)
PREDICTION_THRESHOLD = 0.5  # CG (Computer Generated/Fake) = 1, OR (Original/Genuine) = 0

# Define characteristics of fake reviews
FAKE_PATTERNS = [
    r'!!+',           # Multiple exclamation marks
    r'[A-Z]{3,}',     # ALL CAPS words
    r'\d+%',          # Percentage claims
    r'(buy|order) now!*',  # Urgent buying calls
    r'limited time',   # Urgency claims
    r'changed my life',  # Hyperbolic claims
    r'miracle',        # Unrealistic claims
    r'(?:^|\s)best ever(?:\s|$)',  # Extreme statements
]

# Promotional patterns that strongly suggest a fake/sponsored/review-for-reward style
PROMO_PATTERNS = [
    r"\bbest product ever\b",
    r"\bmust buy\b",
    r"\bhighly recommend\b",
    r"\b5 stars\b",
    r"\bfive stars\b",
    r"\bfree in exchange\b",
    r"\bfree sample\b",
    r"\bguaranteed results\b",
    r"\b100% guaranteed\b",
    r"\btry it now\b",
    r"\bno competition\b",
    r"\buse coupon\b",
    r"\bcredit or refund\b",
    r"\bmust have\b",
]

# Define characteristics of genuine reviews
GENUINE_PATTERNS = [
    r'\d+ months',    # Specific time periods
    r'\d+ days',      # Specific time periods
    r'\d+ hours',     # Specific measurements
    r'pros?:.+cons?:', # Pros and cons format
    r'however|but|although',  # Balanced opinions
    r'after \d+',     # Usage timeline
    r'\d+(\.\d+)?',   # Specific measurements
    r'could be better',  # Balanced criticism
]

# Additional genuine signals (usage/time phrases) that commonly indicate a real
# user describing experience over time. We check these against the raw text
# (not the cleaned text) because punctuation/digits are informative here.
ADDITIONAL_GENUINE_PATTERNS = [
    r"\bI've been using\b",
    r"\bI have been using\b",
    r"\bI've had\b",
    r"\bI have had\b",
    r"\bI've used\b",
    r"\bI used this for\b",
    r"\bused for \d+\b",
    r"\bfor \d+ (?:years|year|months|month|days|day)\b",
    r"\bowned for\b",
    r"\bbeen using for\b",
    r"\bI've owned\b",
    r"\bI've had mine for\b",
    r"\bfor the past \d+\b",
]

# When applying the genuine-override, only override if model fake confidence is
# below this threshold (0-1). This prevents flipping when model is very sure
# the review is fake.
# Make the genuine-phrase override more permissive: if the model isn't
# virtually certain the example is fake, prefer flipping to genuine when
# the user explicitly describes long-term usage. Raise this threshold
# if you want the heuristic to be even more aggressive.
GENUINE_OVERRIDE_MAX_FAKE_PROB = 0.99

try:
    stop_words = set(stopwords.words('english'))
except Exception as e:
    # If stopwords corpus is missing or fails to load, fall back to an empty set
    print("Warning: could not load NLTK stopwords:", e)
    stop_words = set()

# Initialize lemmatizer, but handle environments where WordNet data/reader misbehaves.
# Initialize lemmatizer and fall back to a stemmer if needed. Avoid calling
# lemmatize() at import time because that forces large WordNet data to load
# and can block in some environments. Individual token lemmatization is
# wrapped in try/except inside clean_text so we can safely initialize here.
try:
    lemmatizer = WordNetLemmatizer()
    stemmer = None
except Exception as e:
    print("Warning: WordNetLemmatizer unavailable at import, falling back to PorterStemmer:", e)
    from nltk.stem import PorterStemmer
    lemmatizer = None
    stemmer = PorterStemmer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    cleaned_tokens = []
    for word in tokens:
        if word in stop_words:
            continue
        try:
            if lemmatizer is not None:
                cleaned_tokens.append(lemmatizer.lemmatize(word))
            elif stemmer is not None:
                cleaned_tokens.append(stemmer.stem(word))
            else:
                cleaned_tokens.append(word)
        except Exception:
            # If lemmatization/stemming fails for a particular token, keep the original
            cleaned_tokens.append(word)
    return ' '.join(cleaned_tokens)


@app.route('/')
def index():
    # serve the existing index.html in project root
    return send_from_directory('.', 'index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        print("\n=== New Prediction Request ===")
        data = request.get_json(force=True)
        text = data.get('text', '')
        
        if not text.strip():
            return jsonify({'prediction': '⚠️ Please enter a review text'}), 400
            
        print(f"Input text: {text[:100]}...")
        
        # Clean and preprocess the text
        cleaned = clean_text(text)
        print(f"Cleaned text: {cleaned[:100]}...")
        
        # Create feature vector
        vector = vectorizer.transform([cleaned])
        print(f"Vector shape: {vector.shape}")
        
        # Scale the features
        scaled_vector = scaler.transform(vector.toarray())
        print(f"Scaled vector shape: {scaled_vector.shape}")
        
        # Get prediction probabilities
        proba = model.predict_proba(scaled_vector)[0]
        fake_prob = proba[1]  # Probability of being a fake review (CG)
        genuine_prob = proba[0]  # Probability of being a genuine review (OR)
        
        print(f"Raw probabilities - Fake: {fake_prob:.3f}, Genuine: {genuine_prob:.3f}")

        # Heuristic: if the original text contains a percent sign or numeric percent
        # patterns (e.g. "50%", "% off") it's a strong signal often seen in
        # synthetic/marketed reviews. Because our text cleaning strips non-alpha
        # characters (so the vectorizer doesn't see "%"), we apply a runtime
        # heuristic override here.
        percent_present = bool(re.search(r"\d+%|%", text))

        # Determine initial prediction from model
        is_fake = fake_prob > PREDICTION_THRESHOLD
        confidence = max(fake_prob, genuine_prob) * 100

        # Prepare override tracking
        override_reason = None

        # Promotional heuristic: detect strong promotional language and force
        # genuine -> fake when the model predicted genuine but the raw text
        # contains clear promotional markers (e.g. "best product ever", "buy now",
        # many exclamation marks, "5 stars"). This addresses cases where the
        # model mistakenly predicts genuine for obviously promotional content.
        promo_present = any(re.search(pat, text, flags=re.I) for pat in PROMO_PATTERNS)
        many_exclaims = bool(re.search(r"!{2,}", text))
        all_caps_words = bool(re.search(r"\b[A-Z]{3,}\b", text))
        if not is_fake and (promo_present or many_exclaims or all_caps_words):
            override_reason = 'heuristic: promotional language'
            is_fake = True
            confidence = max(confidence, 95.0)

        # If percent sign present and model predicted GENUINE (i.e. is_fake False),
        # apply the percent heuristic but only for discount/marketing contexts.
        # Avoid overriding for material descriptions like "100% cotton".
        if percent_present and not is_fake:
            # discount-like patterns
            discount_like = bool(re.search(r"\b(off|discount|save|sale|coupon|deal|% off)\b", text, flags=re.I))
            if discount_like:
                override_reason = (override_reason + '; ' if override_reason else '') + "heuristic: discount % present"
                is_fake = True
                confidence = max(confidence, 95.0)

        # Additional protective heuristic: if the raw text contains usage/time
        # phrases that indicate real user experience (e.g. "I've been using",
        # "for 2 years", "used for 6 months"), and the model predicted FAKE,
        # we may flip to GENUINE provided the model isn't highly confident fake.
        genuine_present = any(re.search(pat, text, flags=re.I) for pat in ADDITIONAL_GENUINE_PATTERNS)
        if genuine_present and is_fake and fake_prob < GENUINE_OVERRIDE_MAX_FAKE_PROB:
            override_reason = (override_reason + '; ' if override_reason else '') + 'heuristic: genuine usage phrase'
            is_fake = False
            # Set a conservative confidence for a heuristic-driven flip to genuine
            confidence = max(confidence, 85.0)
        
        # Format the result
        if is_fake:
            emoji = "🚫"
            label = "Fake Review (Computer Generated)"
        else:
            emoji = "✅"
            label = "Genuine Review (Original)"
            
        # Add confidence level
        if confidence < 60:
            qualifier = "Possibly"
        elif confidence < 80:
            qualifier = "Likely"
        else:
            qualifier = "Very Likely"
            
        # Construct final prediction text
        prediction = f"{emoji} {qualifier} {label} (Confidence: {confidence:.1f}%)"
        print(f"Final prediction: {prediction}")
        response = {'prediction': prediction}
        if override_reason:
            response['override_reason'] = override_reason
        
        return jsonify(response)
        
    except Exception as e:
        print("Error during prediction:")
        print(traceback.format_exc())  # Print full error traceback
        return jsonify({
            'prediction': '❌ Error analyzing review. Please try again.',
            'error_details': str(e)
        }), 500
        
if __name__ == '__main__':
    # Run in debug mode on port 5000
    app.run(host='127.0.0.1', port=5000, debug=True)
