import re
import joblib

# Load model
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

while True:

    article = input("\nEnter News Article:\n")

    article = clean_text(article)

    article_vec = vectorizer.transform([article])

    prediction = model.predict(article_vec)[0]

    probability = model.predict_proba(article_vec)

    confidence = max(probability[0]) * 100

    if prediction == 1:
        print(f"\nREAL NEWS")
    else:
        print(f"\nFAKE NEWS")

    print(f"Confidence: {confidence:.2f}%")