# Team-Bit-Busters
Fake review detector

# Fake vs Genuine Review Classifier (Flask Service)

## Summary (one-liner)
This project is a lightweight Flask service that classifies product reviews as **Fake (Computer Generated — label CG)** or **Genuine (Original — label OR)** using a **TF-IDF + StandardScaler + LogisticRegression** model, with a few runtime heuristics (percent/discount and genuine-usage phrases) to correct observed edge cases.

---

## Contract (inputs, outputs, success)

### **Input**
JSON POST to `/predict` containing:
```json
{
  "text": "<review text>"
}

