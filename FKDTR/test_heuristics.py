from app import app
import json

c = app.test_client()

samples = [
    "I've been using this for 2 years and it still works great.",
    "Used for 6 months, very satisfied",
    "100% cotton sheets - love them",
    "25% off sale, best deal!",
]

for s in samples:
    r = c.post('/predict', json={'text': s})
    print('INPUT:', s)
    print(json.dumps(r.get_json(), indent=2, ensure_ascii=False))
    print('---')
