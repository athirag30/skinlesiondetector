
'''
from flask import Flask, request, jsonify
from flask_cors import CORS
from keras.models import load_model
from utils.preprocess import preprocess_image
import numpy as np
import json
import os
from datetime import datetime
import re
import requests

app = Flask(__name__)
CORS(app)

# Load skin lesion classification model
model = load_model("model/final_efficient_ham10000_model.keras")
LOG_FILE = "prediction_logs.json"

# Skin lesion classes
class_labels = [
    "Actinic keratoses", "Basal cell carcinoma", "Benign keratosis",
    "Dermatofibroma", "Melanoma", "Melanocytic nevi", "Vascular lesions"
]

# Groq API Key
GROQ_API_KEY = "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"

# 🔍 Predict Endpoint
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    if "image" not in data:
        return jsonify({"error": "Image data missing"}), 400

    image_base64 = re.sub('^data:image/.+;base64,', '', data["image"])
    image_array = preprocess_image(data["image"])
    prediction = model.predict(image_array)[0]

    predicted_index = int(np.argmax(prediction))
    predicted_label = class_labels[predicted_index]
    confidence = float(np.max(prediction))

    log_entry = {
        "image": image_base64,
        "label": predicted_label,
        "confidence": round(confidence, 4),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    try:
        logs = json.load(open(LOG_FILE)) if os.path.exists(LOG_FILE) else []
        logs.append(log_entry)
        json.dump(logs, open(LOG_FILE, "w"), indent=2)
    except Exception as e:
        print("Error logging prediction:", e)

    return jsonify({
        "prediction_index": predicted_index,
        "prediction_label": predicted_label,
        "confidence": round(confidence, 4)
    })

# 📜 Get Prediction Logs
@app.route("/logs", methods=["GET"])
def get_logs():
    if os.path.exists(LOG_FILE):
        return jsonify(json.load(open(LOG_FILE)))
    return jsonify([])

# 🧹 Clear Logs
@app.route("/clear-logs", methods=["DELETE"])
def clear_logs():
    try:
        if os.path.exists(LOG_FILE):
            os.remove(LOG_FILE)
        return jsonify({"message": "Logs cleared."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# 💬 Groq Assistant (focused on skin & site support only)
@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json.get("message")
    print("User asked:", user_input)

    try:
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }

        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful virtual assistant for a skin lesion detection website. "
                        "Your job is to ONLY answer questions related to skin conditions, lesions, dermatology, skin cancer, or symptoms/treatments. "
                        "You can also help the user understand how to use the website (uploading images, getting predictions, checking analytics, etc). "
                        "If someone asks which hospital to visit, direct them to the 'Clinics' section of the site. "
                        "Politely refuse unrelated questions outside of dermatology and site guidance."
                    )
                },
                {
                    "role": "user",
                    "content": user_input
                }
            ],
            "model": "llama3-70b-8192"  # Groq-supported model
        }

        response = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload)
        data = response.json()
        print("Groq response:", json.dumps(data, indent=2))

        if "choices" in data and len(data["choices"]) > 0:
            reply = data["choices"][0]["message"]["content"]
        else:
            reply = "⚠️ Sorry, I couldn't generate a response. Please try again."

        return jsonify({"reply": reply})

    except Exception as e:
        print("❌ Assistant Error:", e)
        return jsonify({"reply": "⚠️ Assistant error. Please try again later."})

# 🚀 Run Flask App
if __name__ == "__main__":
    app.run(debug=True)
'''

from flask import Flask, request, jsonify, session
from flask_cors import CORS
from keras.models import load_model
from utils.preprocess import preprocess_image
import numpy as np
import json
import os
import re
from datetime import datetime
import requests

app = Flask(__name__)
app.secret_key = "your-secret-key"  # Required for session
CORS(app, supports_credentials=True)

# Load the skin lesion model
model = load_model("model/final_efficient_ham10000_model.keras")
LOG_FILE = "prediction_logs.json"
class_labels = [
    "Actinic keratoses", "Basal cell carcinoma", "Benign keratosis",
    "Dermatofibroma", "Melanoma", "Melanocytic nevi", "Vascular lesions"
]

GROQ_API_KEY = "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"
GROQ_MODEL = "llama3-70b-8192"  # Updated, supported model

# ========== ROUTES ==========

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    if "image" not in data:
        return jsonify({"error": "Image data missing"}), 400

    image_base64 = re.sub('^data:image/.+;base64,', '', data["image"])
    image_array = preprocess_image(data["image"])
    prediction = model.predict(image_array)[0]

    predicted_index = int(np.argmax(prediction))
    predicted_label = class_labels[predicted_index]
    confidence = float(np.max(prediction))

    log_entry = {
        "image": image_base64,
        "label": predicted_label,
        "confidence": round(confidence, 4),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    try:
        logs = json.load(open(LOG_FILE)) if os.path.exists(LOG_FILE) else []
        logs.append(log_entry)
        json.dump(logs, open(LOG_FILE, "w"), indent=2)
    except Exception as e:
        print("Logging error:", e)

    return jsonify({
        "prediction_index": predicted_index,
        "prediction_label": predicted_label,
        "confidence": round(confidence, 4)
    })

@app.route("/logs", methods=["GET"])
def get_logs():
    if os.path.exists(LOG_FILE):
        return jsonify(json.load(open(LOG_FILE)))
    return jsonify([])

@app.route("/clear-logs", methods=["DELETE"])
def clear_logs():
    try:
        if os.path.exists(LOG_FILE):
            os.remove(LOG_FILE)
        return jsonify({"message": "Logs cleared."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json.get("message")
    print("User asked:", user_input)

    # Initialize conversation history if not present
    if "conversation" not in session:
        session["conversation"] = [
            {
                "role": "system",
                "content": (
                    "You are a knowledgeable and friendly skin health assistant. "
                    "You can answer questions only related to skin lesions, skin conditions, and all types of skin cancer. "
                    "Also help users understand how to use this website, including prediction, upload, dashboard, and clinics section. "
                    "When asked about hospitals, always guide them to the 'Clinics' section of the site. "
                    "Avoid answering anything not related to dermatology or skin health."
                )
            }
        ]

    # Append user message to session history
    session["conversation"].append({"role": "user", "content": user_input})

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": GROQ_MODEL,
        "messages": session["conversation"]
    }

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=payload
        )
        data = response.json()
        print("Groq response:", json.dumps(data, indent=2))

        if "choices" in data and len(data["choices"]) > 0:
            reply = data["choices"][0]["message"]["content"]
            # Add assistant reply to session history
            session["conversation"].append({"role": "assistant", "content": reply})
        else:
            reply = "⚠️ Sorry, I couldn't generate a response. Please try again."

    except Exception as e:
        print("❌ Chat error:", e)
        reply = "⚠️ Network error."

    return jsonify({"reply": reply})

# ========== RUN SERVER ==========
if __name__ == "__main__":
    app.run(debug=True)

