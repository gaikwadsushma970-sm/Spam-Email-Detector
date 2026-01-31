from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# -----------------------------
# Sample Email Dataset
# -----------------------------
data = {
    "email": [
        "Congratulations! You won a free lottery prize",
        "Call this number now to claim your reward",
        "Limited offer! Buy now and get 50% discount",
        "Meeting scheduled tomorrow at 10 AM",
        "Please find the attached project report",
        "Let's have lunch together today",
        "Earn money fast working from home",
        "Urgent! Your account has been compromised",
        "Project deadline is next Monday",
        "Happy birthday! Have a great day"
    ],
    "label": [
        "spam", "spam", "spam",
        "ham", "ham", "ham",
        "spam", "spam",
        "ham", "ham"
    ]
}

df = pd.DataFrame(data)
df["label"] = df["label"].map({"spam": 1, "ham": 0})

# -----------------------------
# Text Vectorization
# -----------------------------
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["email"])
y = df["label"]

# -----------------------------
# Train Model
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = MultinomialNB()
model.fit(X_train, y_train)

# -----------------------------
# Flask App
# -----------------------------
app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    if request.method == "POST":
        email_text = request.form["email_text"]
        email_vector = vectorizer.transform([email_text])
        pred = model.predict(email_vector)
        prediction = "SPAM 📛" if pred[0] == 1 else "NOT Spam ✅"
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True, port=8000)
