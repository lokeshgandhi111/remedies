
from flask import Flask, request, jsonify
from predict import predict

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict_api():
    data = request.json
    symptoms = data.get("symptoms", "")
    return jsonify(predict(symptoms))

if __name__ == "__main__":
    app.run(port=5005,debug=False)
