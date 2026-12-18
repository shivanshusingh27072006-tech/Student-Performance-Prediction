from pathlib import Path
import argparse
from joblib import load
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Estimate a practice score.")
parser.add_argument("--hours", type=float, required=True, help="Daily study hours")
parser.add_argument("--attendance", type=float, required=True, help="Attendance percentage")
parser.add_argument("--previous-score", type=float, required=True, help="Previous score")
args = parser.parse_args()
model_path = ROOT / "models" / "student_score_model.joblib"
if not model_path.exists():
    raise SystemExit("Model missing. Run: python src/train.py")
model = load(model_path)
row = pd.DataFrame([{"study_hours": args.hours, "attendance": args.attendance, "previous_score": args.previous_score}])
score = float(model.predict(row)[0])
print(f"Estimated practice score: {score:.1f}/100")
print("Educational estimate only; actual performance depends on many factors.")
