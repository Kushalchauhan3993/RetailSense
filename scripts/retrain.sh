#!/bin/bash
# Quick retrain script
echo "Retraining RetailSense models..."
python src/training/trainer.py
echo "Done! Check data/processed/training_metrics.json"
