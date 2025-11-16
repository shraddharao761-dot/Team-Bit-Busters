import requests
import time
from termcolor import colored

def test_review(review, category):
    print(f"\nTesting {category} Review:", review)
    try:
        response = requests.post('http://localhost:5000/predict', 
                               json={'text': review})
        result = response.json()
        print("Result:", result['prediction'])
        print("-" * 80)
    except Exception as e:
        print("Error testing review:", e)
    time.sleep(1)

# ================ GENUINE REVIEWS ================

genuine_electronics = [
    # Detailed TV review
    """Purchased this 55" TV three weeks ago. Picture quality is excellent in bright rooms, 
    though blacks could be deeper in dark scenes. Gaming mode has 12ms input lag which is good. 
    The built-in speakers are average - ended up connecting a soundbar.""",

    # Phone review with long-term usage
    """Had this phone for 8 months now. Battery still lasts about 1.5 days with moderate use. 
    Camera struggles in low light but takes great shots outdoors. Fingerprint sensor works 90% 
    of the time. Screen got a few micro-scratches even with a protector."""
]

genuine_home_appliances = [
    # Washing machine review
    """This washer handles large loads well. The eco mode takes 2.5 hours but saves energy. 
    It's quieter than my old one but still makes some noise during the spin cycle. 
    The door seal needs regular cleaning to prevent mold.""",

    # Air purifier review
    """Running this air purifier for 2 months in my bedroom. Filter change indicator came on 
    last week. Noise level is acceptable on low (about as loud as a fan), but high speed is 
    quite noisy. Noticed less dust on surfaces, but took about 2 weeks to see the difference."""
]

genuine_clothing = [
    # Jeans review
    """Ordered my usual size 32/30, fits slightly loose in the waist but good in length. 
    Denim quality is decent for the price. Washed three times so far, minimal color fade. 
    Pocket stitching started coming loose but fixed it easily.""",

    # Running shoes review
    """Using these for daily 5k runs. Good grip on pavement, less so on wet surfaces. 
    Started showing wear on the outer heel after 200 miles. Comfortable for long runs 
    but run about half size small - had to exchange my first pair."""
]

# ================ FAKE REVIEWS ================

fake_promotional = [
    # Overly promotional supplement review
    """🔥 INCREDIBLE WEIGHT LOSS MIRACLE! Lost 30 pounds in just 1 week! 
    No diet, no exercise, just take this amazing pill! Scientists are shocked! 
    Don't wait, changed my life forever! Results guaranteed 100%!!!!!""",

    # Affiliate marketing style
    """This is the ONLY product you'll ever need! I researched EVERY option out there, 
    and nothing comes close! Use my code 'INFLUENCER20' for 20% off! Running out fast! 
    #blessed #ad #sponsored"""
]

fake_competitor = [
    # Competitor bashing
    """Don't waste your money on Brand X or Brand Y! They're all scams! 
    This is the ONLY real product that works! Others are cheap copies! 
    Trust me, I've tried them all! This one is PERFECT in every way!!!""",

    # False authority
    """As a top scientist with 40 years experience, I can confirm this product 
    is revolutionary! Nothing else on the market uses this secret formula! 
    Every doctor recommends this! 100% safe and effective!!!!"""
]

fake_unrealistic = [
    # Unrealistic results
    """Day 1: Started using cream, ALL wrinkles GONE! 
    Look 20 years younger instantly! Everyone thinks I'm my daughter's sister now! 
    Celebrities use this secret product! Better than surgery!!!""",

    # Suspicious timing
    """Just opened the package 5 minutes ago and HAD to write this review! 
    Already seeing AMAZING results! Ordering 10 more right now! 
    This will sell out fast! Don't wait! Life-changing product!!!!"""
]

print("\n========== TESTING GENUINE REVIEWS ==========")

print("\n----- Electronics -----")
for review in genuine_electronics:
    test_review(review, "Genuine Electronics")

print("\n----- Home Appliances -----")
for review in genuine_home_appliances:
    test_review(review, "Genuine Appliance")

print("\n----- Clothing -----")
for review in genuine_clothing:
    test_review(review, "Genuine Clothing")

print("\n========== TESTING FAKE REVIEWS ==========")

print("\n----- Promotional Fake Reviews -----")
for review in fake_promotional:
    test_review(review, "Fake Promotional")

print("\n----- Competitor Bashing Fake Reviews -----")
for review in fake_competitor:
    test_review(review, "Fake Competitor")

print("\n----- Unrealistic Claims Fake Reviews -----")
for review in fake_unrealistic:
    test_review(review, "Fake Unrealistic")

print("\n=== GENUINE REVIEW CHARACTERISTICS ===")
print("1. Specific measurements and numbers (e.g., '2.5 hours', '200 miles')")
print("2. Balanced pros and cons")
print("3. Realistic timeline of usage")
print("4. Detailed product-specific observations")
print("5. Mentions of real limitations or issues")
print("6. Natural language without excessive punctuation")
print("7. Relevant technical details")
print("8. Reasonable expectations and results")

print("\n=== FAKE REVIEW CHARACTERISTICS ===")
print("1. Excessive punctuation and capital letters")
print("2. Unrealistic or immediate results")
print("3. Marketing language and promotional codes")
print("4. Extreme superlatives ('BEST EVER', 'PERFECT')")
print("5. Aggressive competitor bashing")
print("6. Suspicious expertise claims")
print("7. Urgency and scarcity tactics")
print("8. Too many exclamation marks")