# Student Performance Prediction

A beginner-friendly machine-learning project that predicts a student's final score from study and attendance features.

## Features
- Small, clearly documented sample dataset.
- Data exploration and model training using scikit-learn.
- MAE and R² evaluation.
- Command-line prediction for a new student.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
python src/predict.py --hours 5 --attendance 90 --previous-score 72
```

This is an educational demonstration, not a validated high-stakes assessment tool. Do not use it to make admissions, grading, or disciplinary decisions.
