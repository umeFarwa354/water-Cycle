from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("water_cycle_model.pkl")

@app.route("/")
def home():
    return "Water Cycle ML Model is Running ✅"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    
    temperature = data.get("temperature")
    humidity = data.get("humidity")
    pressure = data.get("pressure")

    prediction = model.predict([[temperature, humidity, pressure]])

    return jsonify({
        "Predicted Stage": prediction[0]
    })

if __name__ == "__main__":
    app.run(debug=True)
