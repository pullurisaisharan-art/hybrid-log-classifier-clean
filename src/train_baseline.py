import argparse
import json
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-features", type=int, default=10000)
    parser.add_argument("--c-value", type=float, default=2.0)
    args = parser.parse_args()

    df = pd.read_csv("data/logs.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=args.max_features)),
        ("clf", LogisticRegression(C=args.c_value, max_iter=1000)),
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    report = classification_report(y_test, preds, output_dict=True)

    Path("artifacts").mkdir(parents=True, exist_ok=True)
    model_path = Path("artifacts/baseline_model.joblib")
    joblib.dump(pipe, model_path)

    report_path = Path("artifacts/classification_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("hybrid-log-classifier")
    with mlflow.start_run():
        mlflow.set_tag("mlflow.user", "Sai Sharan")
        mlflow.log_param("max_features", args.max_features)
        mlflow.log_param("c_value", args.c_value)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("macro_f1", f1)
        mlflow.log_artifact(str(report_path))
        mlflow.sklearn.log_model(pipe, artifact_path="model")

    print(f"Saved {model_path} | accuracy={acc:.4f} | macro_f1={f1:.4f}")

if __name__ == "__main__":
    main()
