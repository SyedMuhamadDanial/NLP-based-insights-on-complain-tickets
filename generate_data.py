import pandas as pd
import random
from datetime import datetime, timedelta

def generate_synthetic_data(num_records=200):
    categories = {
        "Shipping & Delivery": [
            "Where is my order? It's been 2 weeks.",
            "Package arrived damaged, the box was crushed.",
            "Delivery person left the package in the rain.",
            "I received the wrong item in my package.",
            "Tracking says delivered but I don't have it.",
            "Can I change my delivery address?",
            "Expedited shipping was too expensive and slow.",
            "The courier was rude when delivering."
        ],
        "Product Quality": [
            "The shirt shrank after the first wash.",
            "Electronic device stopped working after a day.",
            "The color looks different from the website.",
            "Poor quality material, very thin fabric.",
            "Missing parts in the assembly kit.",
            "Product feels cheap and plasticky.",
            "Zipper broke immediately.",
            "Battery life is much shorter than advertised."
        ],
        "Account & Login": [
            "Cannot reset my password, link is broken.",
            "I'm locked out of my account.",
            "How do I update my payment method?",
            "Keep getting logged out of the app.",
            "Two-factor authentication code never arrives.",
            "Account history is missing.",
            "Cannot delete my account.",
            "App crashes when I try to login."
        ],
        "Billing & Refunds": [
            "Charged twice for the same order.",
            "Still haven't received my refund.",
            "Discount code didn't apply at checkout.",
            "Why is there a hidden fee on my bill?",
            "Requesting a refund for a returned item.",
            "Invoice is incorrect.",
            "Subscription renewed without my consent.",
            "Cannot find where to download my receipt."
        ],
        "Feature Requests": [
            "Please add a dark mode to the app.",
            "Would love to see more size options.",
            "Can you add support for PayPal?",
            "Need a way to filter by sustainable materials.",
            "App needs a wishlist feature.",
            "Please bring back the old layout.",
            "Add detailed sizing charts.",
            "Notification settings are too limited."
        ]
    }

    data = []
    start_date = datetime.now() - timedelta(days=90)

    for i in range(num_records):
        category = random.choice(list(categories.keys()))
        base_text = random.choice(categories[category])
        
        # Add some variation
        variations = [
            "", 
            " Please help.", 
            " This is frustrating.", 
            " Urgently need assistance.", 
            " What should I do?",
            " I am very disappointed.",
            " Thanks in advance."
        ]
        text = base_text + random.choice(variations)
        
        timestamp = start_date + timedelta(days=random.randint(0, 90), hours=random.randint(0, 23))
        
        data.append({
            "ticket_id": f"TKT-{1000+i}",
            "timestamp": timestamp,
            "category": category, # Ground truth for validation
            "text": text
        })

    df = pd.DataFrame(data)
    return df

if __name__ == "__main__":
    df = generate_synthetic_data(300)
    output_path = "NLP insights system/customer_support_tickets.csv"
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} synthetic tickets and saved to {output_path}")
    print(df.head())
