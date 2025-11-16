import requests
import time

def test_review(review):
    print("\nTesting Review:", review)
    try:
        response = requests.post('http://localhost:5000/predict', 
                               json={'text': review})
        result = response.json()
        print("Result:", result['prediction'])
        print("-" * 80)
    except Exception as e:
        print("Error testing review:", e)
    time.sleep(1)  # Small delay between requests

# Example Fake Reviews
print("\n=== TESTING FAKE REVIEWS ===\n")

fake_reviews = [
    # Over-enthusiastic with excessive punctuation
    "AMAZING PRODUCT!!!!! Best thing I've ever bought!!!! Life-changing!!!! 10/10 MUST BUY NOW!!!!!",
    
    # Paid/incentivized review
    "I received this product for free in exchange for my honest review. Everything about it is perfect! No flaws at all!",
    
    # Unrealistic claims
    "Just got this 5 minutes ago and already lost 20 pounds! Miracle product! Buying 10 more!",
    
    # Marketing language
    "Don't miss out on this revolutionary product! Limited time offer! Will change your life forever! Act now!",
    
    # Generic praise without details
    "Great product. Works perfectly. Exactly what I needed. Best purchase ever. Highly recommend to everyone.",
    
    # Competitor bashing
    "All other brands are terrible compared to this. Don't waste money on other products. This is the only one that works!"
]

# Example Genuine Reviews
print("\n=== TESTING GENUINE REVIEWS ===\n")

genuine_reviews = [
    # Balanced with pros and cons
    "Pretty good laptop for the price. Battery life is about 6 hours, which is decent. The screen could be brighter, but performance is solid for everyday tasks.",
    
    # Specific details and personal experience
    "Been using this coffee maker for 3 months now. Makes great espresso, though it takes about 2 minutes to heat up. The milk frother works well but needs regular cleaning.",
    
    # Moderate tone with real issues
    "The headphones are comfortable for long wearing, good sound quality. Had an issue with the right ear cup after 2 weeks, but customer service replaced it quickly.",
    
    # Verified purchase with timeline
    "Bought these running shoes last month. Done about 50 miles in them so far. Good grip on wet surfaces, but they run slightly small - had to go half size up.",
    
    # Mixed feedback
    "The stand mixer works great for bread dough and cake batter. A bit loud on high speed, and the splash guard doesn't fit perfectly, but overall I'm satisfied with the purchase.",
    
    # Long-term usage review
    "Have been using this skincare product for 6 months. Saw improvement in skin texture after about 4 weeks. Not a miracle worker, but definitely helps with minor blemishes. A bit pricey though."
]

print("Testing Fake Reviews...")
for review in fake_reviews:
    test_review(review)

print("\nTesting Genuine Reviews...")
for review in genuine_reviews:
    test_review(review)

print("\nKey Characteristics of Fake Reviews:")
print("1. Excessive punctuation (!!!!)")
print("2. ALL CAPS for emphasis")
print("3. Unrealistic or immediate results")
print("4. No specific details about usage")
print("5. Marketing-style language")
print("6. Extreme praise without balance")
print("7. Suspicious timing claims")
print("8. Generic superlatives")

print("\nKey Characteristics of Genuine Reviews:")
print("1. Balanced pros and cons")
print("2. Specific details about usage")
print("3. Realistic timeline of use")
print("4. Moderate tone")
print("5. Mentions of real issues or limitations")
print("6. Personal experience details")
print("7. Specific use cases")
print("8. Realistic expectations")