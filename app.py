import os
import pickle

import numpy as np
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "perceptron.pkl")

# Model was trained on exactly these 2 features, in this order
FEATURES = ["cgpa", "resume_score"]
LABELS = {0: "Not Placed", 1: "Placed"}

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Perceptron Predictor</title>
  <style>
    body{font-family:system-ui,sans-serif;background:#f4f6fb;margin:0;display:flex;
         justify-content:center;align-items:center;min-height:100vh}
    .card{background:#fff;padding:2rem;border-radius:14px;width:340px;
          box-shadow:0 8px 30px rgba(0,0,0,.08)}
    h1{font-size:1.3rem;margin:0 0 1.2rem}
    label{display:block;font-size:.85rem;margin:.8rem 0 .3rem;color:#444}
    input{width:100%;padding:.6rem;border:1px solid #ccd;border-radius:8px;box-sizing:border-box}
    button{margin-top:1.2rem;width:100%;padding:.7rem;border:0;border-radius:8px;
           background:#4f46e5;color:#fff;font-size:1rem;cursor:pointer}
    .result{margin-top:1.2rem;padding:.8rem;border-radius:8px;text-align:center;font-weight:600}
    .ok{background:#dcfce7;color:#166534}.no{background:#fee2e2;color:#991b1b}
    .err{background:#fef9c3;color:#854d0e}
  </style>
</head>
<body>
  <div class="card">
    <h1>Perceptron Predictor</h1>
    <form method="post" action="/">
      <label>CGPA</label>
      <input type="number" step="any" name="cgpa" value="{{ cgpa or '' }}" required>
      <label>Resume Score</label>
      <input type="number" step="any" name="resume_score" value="{{ resume_score or '' }}" required>
      <button type="submit">Predict</button>
    </form>
    {% if error %}<div class="result err">{{ error }}</div>
    {% elif result is not none %}
      <div class="result {{ 'ok' if result == 1 else 'no' }}">{{ label }}</div>
    {% endif %}
  </div>
</body>
</html>
"""


def predict(cgpa, resume_score):
    x = np.array([[float(cgpa), float(resume_score)]])
    pred = int(model.predict(x)[0])
    return pred, LABELS.get(pred, str(pred))


@app.route("/", methods=["GET", "POST"])
def home():
    ctx = {"result": None, "label": None, "error": None, "cgpa": None, "resume_score": None}
    if request.method == "POST":
        try:
            ctx["cgpa"] = request.form["cgpa"]
            ctx["resume_score"] = request.form["resume_score"]
            ctx["result"], ctx["label"] = predict(ctx["cgpa"], ctx["resume_score"])
        except (KeyError, ValueError):
            ctx["error"] = "Please enter valid numbers."
    return render_template_string(PAGE, **ctx)


@app.route("/predict", methods=["POST"])
def api_predict():
    """JSON API. Body: {"cgpa": 8.2, "resume_score": 75}"""
    data = request.get_json(silent=True) or {}
    try:
        pred, label = predict(data["cgpa"], data["resume_score"])
    except (KeyError, TypeError, ValueError):
        return jsonify(error=f"Send JSON with numeric fields: {FEATURES}"), 400
    return jsonify(prediction=pred, label=label)


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
