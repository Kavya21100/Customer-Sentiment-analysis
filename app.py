from flask import Flask, render_template, request, jsonify
import pickle
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, needed for Flask
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# Load model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


def get_prediction(text):
    """Runs the model on a piece of text and returns the predicted label
    along with the confidence (probability) for each class."""
    vector = vectorizer.transform([text])
    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]
    class_probs = dict(zip(model.classes_, probabilities))
    confidence = round(class_probs[prediction] * 100, 2)
    return prediction, confidence, class_probs


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    conversation = request.form["conversation"]
    prediction, confidence, class_probs = get_prediction(conversation)

    # Build a pie chart of the actual predicted probabilities for each class
    labels = list(class_probs.keys())
    values = [class_probs[label] * 100 for label in labels]

    plt.figure(figsize=(4, 4))
    plt.pie(values, labels=labels, autopct='%1.1f%%')
    plt.title("Sentiment Confidence Breakdown")

    if not os.path.exists("static"):
        os.makedirs("static")

    chart_path = "static/chart.png"
    plt.savefig(chart_path)
    plt.close()

    return render_template(
        "index.html",
        prediction_text=f"Predicted Sentiment: {prediction}",
        confidence_text=f"Confidence: {confidence}%",
        conversation=conversation,
        chart_path=chart_path
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """REST API endpoint: returns the predicted label and confidence score
    as JSON, for programmatic / real-time use."""
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")

    if not text:
        return jsonify({"error": "Please provide 'text' in the request body."}), 400

    prediction, confidence, class_probs = get_prediction(text)

    return jsonify({
        "text": text,
        "prediction": prediction,
        "confidence": confidence,
        "class_probabilities": {k: round(v * 100, 2) for k, v in class_probs.items()}
    })


if __name__ == "__main__":
    app.run(debug=True)
