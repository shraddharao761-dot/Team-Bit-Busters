from app import app
import json

c = app.test_client()

samples = [
    "BEST PRODUCT EVER!!! Changed my life — buy now!!!",
    "Get yours today and save 50% — limited time offer!",
    "I couldn't believe how amazing this is, five stars, five stars!",
    "This is the miracle cure everyone needs, totally worth every penny.",
    "Order now, stock running out, use coupon CODE123 for 60% off.",
    "Works perfectly — I gave it to 10 friends and they loved it.",
    "Unbelievable quality for the price, you must buy this ASAP!!!",
    "Received free in exchange for my honest review — fantastic!",
]

for s in samples:
    r = c.post('/predict', json={'text': s})
    print('INPUT:', s)
    print(json.dumps(r.get_json(), indent=2, ensure_ascii=False))
    print('---')
