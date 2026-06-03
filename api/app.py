"""
RetailSense - Flask REST API
Run: python api/app.py
"""

import sys, os, time, logging
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, jsonify, request
from flask_cors import CORS
from src.inference.predictor import RetailPredictor
from src.monitoring.tracker import ModelMonitor

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Paths relative to project root
BASE_DIR  = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(BASE_DIR, "data", "processed")
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "supermarket_sales.csv")

predictor = RetailPredictor(model_dir=MODEL_DIR, data_path=DATA_PATH)
monitor   = ModelMonitor(log_path=os.path.join(MODEL_DIR, "prediction_log.json"))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":  "healthy",
        "service": "RetailSense API",
        "version": "1.0.0"
    })


@app.route("/summary", methods=["GET"])
def summary():
    try:
        return jsonify(predictor.get_historical_summary())
    except Exception as e:
        monitor.log_error()
        return jsonify({"error": str(e)}), 500


@app.route("/actuals", methods=["GET"])
def actuals():
    days = int(request.args.get("days", 60))
    try:
        return jsonify(predictor.get_recent_actuals(days=days))
    except Exception as e:
        monitor.log_error()
        return jsonify({"error": str(e)}), 500


@app.route("/forecast", methods=["GET"])
def forecast():
    steps = int(request.args.get("steps", 30))
    start = time.time()
    try:
        result  = predictor.forecast_arima(steps=steps)
        latency = (time.time() - start) * 1000
        if "predictions" in result:
            avg_pred = sum(result["predictions"]) / len(result["predictions"])
            monitor.log_prediction("arima", steps, avg_pred, latency)
        result["latency_ms"] = round(latency, 1)
        return jsonify(result)
    except Exception as e:
        monitor.log_error()
        return jsonify({"error": str(e)}), 500


@app.route("/metrics", methods=["GET"])
def metrics():
    try:
        return jsonify(monitor.get_stats())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("\n RetailSense API starting on http://127.0.0.1:5000")
    print(" Endpoints: /health  /summary  /actuals  /forecast  /metrics\n")
    app.run(debug=True, host="0.0.0.0", port=5000)