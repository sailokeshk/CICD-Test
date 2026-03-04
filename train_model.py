import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample dataset (simple for lab)

"""data = {
    "text": [
        "Win money now!!!",
        "Congratulations, you won a prize",
        "Call me later",
        "Let's meet tomorrow",
        "Claim your free gift",
        "Important bank update",
        "Limited time offer!!!",
        "How are you?"
    ],
    "label": [1, 1, 0, 0, 1, 0, 1, 0]
}"""

data = {
    "text": [
        # SPAM (1) - Promotional/urgent/scammy (40 samples)
        "Win $1000 cash NOW!!! Click here immediately",
        "Congratulations! You've won a free iPhone 15",
        "Claim your $500 Walmart gift card today",
        "URGENT: Your account needs verification NOW",
        "Free Netflix subscription for life - claim here",
        "You've been selected for exclusive cruise giveaway",
        "Limited time: 90% off all products!!!",
        "Earn $50/hour from home - start today",
        "Your loan is approved - $10K ready now",
        "Hot singles waiting to chat with you tonight",
        "Update your payment info to avoid suspension",
        "Free Amazon gift card - limited stock!!!",
        "Millionaire mentor reveals secret to riches",
        "Your package is waiting - pay shipping fee",
        "Win a brand new Tesla Model Y giveaway",
        "Emergency: suspicious activity on your account",
        "Get 100% free credit score boost instantly",
        "Exclusive VIP membership - join before midnight",
        "Your PayPal account has been limited - fix now",
        "Free PS5 giveaway - first 100 claimants only",
        "Debt consolidation - 0% interest for 12 months",
        "Hot deal: iPhone 14 for $99 only today",
        "You've inherited $1.2 million - contact us",
        "Bank alert: unauthorized transaction detected",
        "Lose 30lbs in 2 weeks - guaranteed results",
        "Free robux codes for Roblox - unlimited supply",
        "Your subscription expires soon - renew discount",
        "Crypto investment doubles your money fast",
        "Winner selected: claim your lottery prize now",
        "Security alert: login from new device detected",
        "Get rich quick with our proven system",
        "Free Steam gift cards - redeem instantly",
        "Your order confirmation #XYZ123 - track here",
        "Act now: 50% off everything storewide!!!",
        "Dating alert: new matches waiting for you",
        "Fix your credit score in 24 hours guaranteed",
        "You've been pre-approved for $25K loan",
        "Free trial ends soon - cancel or pay now",
        "Huge sale: buy one get one FREE!!!",
        "Your account will be deleted in 24 hours",
        "Insane deal: MacBook Pro for $299 only",
        
        # HAM (0) - Normal conversation/work (60 samples)
        "Hey, are you free for lunch tomorrow?",
        "Meeting scheduled for 2 PM today",
        "Thanks for your email, I'll review it",
        "How was your weekend?",
        "Please send the updated report by EOD",
        "Call me when you get a chance",
        "What's the status on project X?",
        "Good morning, hope you're well",
        "Confirming our 3 PM call today",
        "Did you receive my previous message?",
        "Let me know your availability this week",
        "Great job on the presentation yesterday",
        "Can you check the attached file?",
        "Weather looks good for the weekend",
        "What's for dinner tonight?",
        "Running late, sorry about that",
        "Need your feedback on this design",
        "How are the kids doing?",
        "Finished the report, sending now",
        "What time should I pick you up?",
        "Team lunch at 12:30 PM today",
        "Please approve this expense report",
        "Gym time? Let's go together",
        "How's the new job going?",
        "Coffee break in 10 minutes?",
        "Check your calendar for tomorrow",
        "Movie night this Friday?",
        "Need help with this Excel formula",
        "Board meeting notes attached",
        "What's the plan for the weekend?",
        "Client called, wants to reschedule",
        "PowerPoint slides ready for review",
        "How do you like the new office?",
        "Dinner reservation at 7 PM confirmed",
        "Quarterly results look promising",
        "Can you cover my shift tomorrow?",
        "Budget proposal needs your sign-off",
        "Traffic is terrible this morning",
        "Team building event next month",
        "Your presentation was excellent",
        "Invoice #12345 paid successfully",
        "Doctor appointment at 10 AM",
        "Sales numbers are up 15% this quarter",
        "Need the contract by COB today",
        "Weekend plans finalized?",
        "Training session at 9 AM sharp",
        "Your input would be appreciated",
        "Flight delayed, arriving late",
        "Project deadline extended to Friday",
        "New hire starting next week",
        "Lunch order: pizza or sandwiches?",
        "System maintenance tonight 2-4 AM",
        "Conference call in 5 minutes",
        "Recipe for tonight's dinner?",
        "Car needs oil change soon",
        "Performance review scheduled",
        "Market research report attached",
        "Gym closed for maintenance today",
        "Birthday party at 6 PM Saturday",
        "Vendor meeting rescheduled to Monday",
        "Code review completed, looks good",
        "Rent payment due tomorrow",
        "Weather forecast: rain all day",
        "Team happy hour after work?"
    ],
    "label": [1]*40 + [0]*60
}

#print(f"Dataset shape: {len(large_spam_data['text'])} samples")
#print(f"Spam ratio: {sum(large_spam_data['label'])/len(large_spam_data['label']):.2%}")
#print("\nSample (first 5):")
#for i in range(5):
#    print(f"Text: '{large_spam_data['text'][i]}' -> Label: {large_spam_data['label'][i]}")


df = pd.DataFrame(data)

# Features & labels
X = df["text"]
y = df["label"]

# Vectorization
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Model training
model = MultinomialNB()
model.fit(X_vectorized, y)

# Save model & vectorizer
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained and saved ✅")
