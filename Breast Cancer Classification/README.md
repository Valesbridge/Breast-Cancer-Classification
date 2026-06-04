Breast Cancer Diagnosis Prediction

This project trains several binary classifiers on the scikit-learn `load_breast_cancer` dataset to predict whether a tumour is malignant (0) or benign (1).

Files
- `train.py`: Main script to load data, train models, evaluate metrics, and save results.
- `requirements.txt`: Python dependencies.

Usage
1. (Optional) Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the training script:

```bash
python train.py
```

Outputs
- `output/results.csv`: Summary of accuracy, precision, recall, F1 and confusion matrix image paths.
- `output/cm_<ModelName>.png`: Confusion matrix plots for each model.
- `output/best_model_<ModelName>.joblib`: The best model by F1-score.
- `output/scaler.joblib`: StandardScaler fitted on training data.

Notes
- Target mapping: 0 = Malignant, 1 = Benign
- Models included: Logistic Regression, KNN, Decision Tree, Random Forest, SVC, Gradient Boosting
