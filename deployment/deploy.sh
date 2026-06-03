#!/bin/bash
# RetailSense Deployment Script

echo "=== RetailSense Deployment ==="

echo "[1/4] Training model..."
python src/training/trainer.py

echo "[2/4] Running tests..."
python -m pytest tests/ -v

echo "[3/4] Building Docker image..."
docker build -t retailsense:latest .

echo "[4/4] Starting services..."
docker-compose up -d

echo ""
echo "RetailSense is running!"
echo "  API:       http://localhost:5000/health"
echo "  Dashboard: http://localhost:8501"
