
import os
import re
import pickle
from pathlib import Path

from flask import Flask, render_template, request
from nltk.stem.porter import PorterStemmer


# Initialize Flask
app = Flask(__name__)


# Locate the saved model file
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Models" / "reviewsense_sentiment.pkl"


# Load saved model artifacts
with open(MODEL_PATH, "rb") as f:
    artifacts = pickle.load(f)

model = artifacts["model"]
cv = artifacts["vectorizer"]
threshold = artifacts["threshold"]
custom_stopwords = artifacts["custom_stopwords"]

stemmer = PorterStemmer()


# Text preprocessing function
def preprocess_review(text):

    review = re.sub(r"[^a-zA-Z]", " ", str(text))
    review = review.lower().split()

    review = [
        stemmer.stem(word)
        for word in review
        if word not in custom_stopwords
    ]

    return " ".join(review)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Sentiment prediction
@app.route("/predict", methods=["POST"])
def predict():

    review = request.form.get("review", "").strip()

    # Validate review
    if not review:
        return render_template(
            "index.html",
            error="Please enter a customer review."
        )

    if len(review) > 5000:
        return render_template(
            "index.html",
            error="Review cannot exceed 5000 characters.",
            review=review
        )

    # Preprocess review
    cleaned_review = preprocess_review(review)

    if not cleaned_review.strip():
        return render_template(
            "index.html",
            error="Please enter a meaningful English review.",
            review=review
        )

    # Convert review into numerical features
    review_vector = cv.transform([cleaned_review])

    # Get probability of negative feedback
    negative_index = list(model.classes_).index(0)

    negative_probability = float(
        model.predict_proba(review_vector)[0, negative_index]
    )

    # Apply classification threshold
    if negative_probability >= threshold:
        prediction = "Negative"
    else:
        prediction = "Positive"

    # Return result to frontend
    return render_template(
        "index.html",
        prediction=prediction,
        negative_probability=negative_probability,
        review=review
    )


if __name__ == "__main__":
    app.run(debug=True)
