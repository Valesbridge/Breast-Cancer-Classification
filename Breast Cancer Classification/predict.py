import os
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


def main(output_dir="output"):
    # Paths
    scaler_path = os.path.join(output_dir, "scaler.joblib")
    # attempt to find the best model file
    best_model = None
    for fname in os.listdir(output_dir):
        if fname.startswith("best_model_") and fname.endswith(".joblib"):
            best_model = os.path.join(output_dir, fname)
            break

    if best_model is None:
        raise FileNotFoundError("No best model found in output/")

    scaler = joblib.load(scaler_path)
    model = joblib.load(best_model)

    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_test_scaled = scaler.transform(X_test)

    y_pred = model.predict(X_test_scaled)

    print(f"Loaded model: {os.path.basename(best_model)}")
    print("\nClassification report on test set:")
    print(classification_report(y_test, y_pred, target_names=["Malignant", "Benign"]))

    # Show a few sample predictions
    print("\nSample predictions (first 5 test samples):")
    for i in range(5):
        sample = X_test_scaled[i].reshape(1, -1)
        pred = model.predict(sample)[0]
        prob = model.predict_proba(sample)[0] if hasattr(model, "predict_proba") else None
        actual = int(y_test.reset_index(drop=True)[i])
        line = f"Index {i}: actual={actual}, predicted={int(pred)}"
        if prob is not None:
            line += f", proba=[{prob[0]:.3f}, {prob[1]:.3f}]"
        print(line)


if __name__ == "__main__":
    main()
