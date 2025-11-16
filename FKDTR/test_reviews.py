import requests
import time

# List of example fake reviews with different characteristics
test_reviews = [
    # Over-enthusiastic with excessive punctuation and superlatives
    "AMAZING PRODUCT!!!!! Best thing I've ever bought in my life!!!! Changed my life completely!!!!! 10/10 MUST BUY!!!!!",
    
    # Generic praise without specific details
    "Great product. Works perfectly. Exactly what I needed. Highly recommend to everyone.",
    
    # Suspicious timing and purchase claims
    "Just received this 2 minutes ago and already it's the best purchase of my life! Ordering 10 more right now!",
    
    # Marketing-style language
    "Don't miss out on this incredible opportunity! Limited time offer! Act now and transform your life with this revolutionary product!",
    
    # Unnatural language patterns and repetition
    "Very good quality product very nice very happy with purchase very recommended to all people buy this product",
    
    # Competitor bashing with vague claims
    "Much better than all other brands. Others are total garbage. This is the only one worth buying. Don't waste money on others.",
    
    # More subtle fake reviews that try to appear genuine
    "I was skeptical at first, but after using this product for just one day, all my problems disappeared. My friends are all asking where I got it!",
    
    # Paid reviewer style
    "I received this product for free in exchange for my honest review. It's absolutely perfect and I couldn't find any flaws whatsoever.",
    
    # Affiliate marketing style
    "After researching all options, I found this to be the perfect solution. Click my link in bio to get 20% off your purchase!",
]

# Test each review
for review in test_reviews:
    print("\nTesting Review:", review)
    response = requests.post('http://localhost:5000/predict', 
                           json={'text': review})
    result = response.json()
    print("Prediction:", result['prediction'])
    print("-" * 80)
    time.sleep(1)  # Add a small delay between requests