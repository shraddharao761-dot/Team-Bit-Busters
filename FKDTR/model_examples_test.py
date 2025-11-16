from app import app
import json

c = app.test_client()

samples = [
    # Strongly promotional / likely fake
    "BEST PRODUCT EVER!!! Changed my life — buy now!!!",
    "Get yours today and save 50% — limited time offer!",
    "Order now, stock running out, use coupon CODE123 for 60% off.",
    "Received free in exchange for my honest review — fantastic!",
    "5 stars, highly recommend, must buy!",

    # Genuine usage phrases
    "I've been using this for 2 years and it still works great.",
    "Used for 6 months, very satisfied",
    "I've had mine for a couple of years and it's still going strong",

    # Material / descriptive (ambiguous)
    "100% cotton sheets - love them",
    "Attractive 100% polyester, soft and comfortable",

    # Short neutral praise (ambiguous)
    "Great product, does what it says",
    "Works fine, happy with the purchase",
]

print('\n=== MODEL EXAMPLES TEST ===\n')
for s in samples:
    r = c.post('/predict', json={'text': s})
    out = r.get_json()
    # Normalize output for printing
    pred = out.get('prediction')
    reason = out.get('override_reason')
    print('INPUT:', s)
    print('PREDICTION:', pred)
    if reason:
        print('OVERRIDE_REASON:', reason)
    print('')

print('Done')
