from flask import Flask, render_template, request
import joblib
import re
import google.generativeai as genai

# ------------------------
# Gemini Setup
# ------------------------

genai.configure(api_key="YOUR_REAL_API_KEY")

gemini_model = genai.GenerativeModel("gemini-2.5-flash")

# ------------------------
# Flask
# ------------------------

app = Flask(__name__)

# ------------------------
# Load ML Model
# ------------------------

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    confidence = None
    summary = None

    if request.method == "POST":

        article = request.form["article"]

        cleaned_article = clean_text(article)

        article_vec = vectorizer.transform([cleaned_article])

        pred = model.predict(article_vec)[0]

        confidence = round(
            max(model.predict_proba(article_vec)[0]) * 100,
            2
        )

        prediction = (
            "REAL NEWS"
            if pred == 1
            else "FAKE NEWS"
        )

        prompt = f"""
You are an AI news analyst.

News Article:
{article}

The machine learning model predicted:
{prediction}

Confidence:
{confidence}%

Please provide:

1. A short summary (3-5 lines)
2. Why this article may be fake or real
3. Advice for students

Keep the response concise.
"""

        response = gemini_model.generate_content(prompt)

        summary = response.text

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        summary=summary
    )


if __name__ == "__main__":
    app.run(debug=True)