import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
import joblib


def load_data():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)
    return X, y, data


def evaluate_model(name, model, X_train, X_test, y_train, y_test, out_dir):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # Save confusion matrix plot
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix: {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    cm_path = os.path.join(out_dir, f"cm_{name}.png")
    plt.tight_layout()
    plt.savefig(cm_path)
    plt.close()

    return {
        "model": name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix_path": cm_path,
        "estimator": model,
    }


def main(output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)

    X, y, dataset = load_data()

    print("Dataset shape:", X.shape)
    print("Class distribution (0=Malignant, 1=Benign):")
    print(y.value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = [
        ("LogisticRegression", LogisticRegression(max_iter=1000, random_state=42)),
        ("KNN", KNeighborsClassifier()),
        ("DecisionTree", DecisionTreeClassifier(random_state=42)),
        ("RandomForest", RandomForestClassifier(random_state=42)),
        ("SVC", SVC(random_state=42)),
        ("GradientBoosting", GradientBoostingClassifier(random_state=42)),
    ]

    results = []
    best = {"f1": -1}

    for name, model in models:
        # For tree-based models scaling is not necessary but doesn't hurt
        res = evaluate_model(
            name, model, X_train_scaled, X_test_scaled, y_train, y_test, output_dir
        )
        results.append(res)
        print(f"{name}: acc={res['accuracy']:.4f}, prec={res['precision']:.4f}, rec={res['recall']:.4f}, f1={res['f1']:.4f}")

        if res["f1"] > best["f1"]:
            best = {"f1": res["f1"], "name": name, "estimator": res["estimator"]}

    # Save results table
    df = pd.DataFrame([
        {k: v for k, v in r.items() if k in ("model", "accuracy", "precision", "recall", "f1", "confusion_matrix_path")}
        for r in results
    ])
    results_csv = os.path.join(output_dir, "results.csv")
    df.to_csv(results_csv, index=False)
    print(f"Saved results to {results_csv}")

    # Save scaler and best model
    scaler_path = os.path.join(output_dir, "scaler.joblib")
    joblib.dump(scaler, scaler_path)
    best_model_path = os.path.join(output_dir, f"best_model_{best['name']}.joblib")
    joblib.dump(best["estimator"], best_model_path)
    print(f"Saved scaler to {scaler_path} and best model to {best_model_path}")


if __name__ == "__main__":
    main()
