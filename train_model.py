import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample dataset (simple for lab)
data = {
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
}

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
