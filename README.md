# Deepfake-Guard


[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/) [![TensorFlow](https://img.shields.io/badge/tensorflow-required-orange.svg)](https://www.tensorflow.org/)


## Overview

Deepfake-Guard is a starter template for detecting deepfakes using CNN-based models. This enhanced version includes a Jupyter notebook that trains on small auto-generated dummy images so you can run experiments anywhere without needing a large dataset.

## Contents
- `deepfake_guard.py` : training & prediction script (template)
- `Deepfake_Guard_Notebook.ipynb` : Notebook with dummy-data training, plots, and prediction demo
- `README.md` : this file (polished)
- `requirements.txt` : dependencies
- `dataset/` : (place your real/fake image folders here)
- `demo_output/` : placeholder for demo outputs

## Quick start (Notebook)
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open the notebook `Deepfake_Guard_Notebook.ipynb` in Jupyter or VSCode and run all cells. The notebook will:
   - generate a small dummy dataset of 64x64 RGB images (labeled 'real' and 'fake')
   - train a tiny CNN for a few epochs
   - show accuracy/loss plots and run a sample prediction

## Notes
- This project is a template and educational tool — replace the dummy data with a real dataset for real experiments.
- Do not commit large datasets or sensitive content to public repositories.
