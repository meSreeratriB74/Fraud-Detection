import joblib
from imblearn.over_sampling import SMOTE

from data_preprocessing import (
    load_data,
    split_features_target,
    scale_features,
    split_data
)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


def train():

    # 1. Load data
    df = load_data("data/raw/creditcard.csv")

    # 2. Split features & target
    X, y = split_features_target(df)

    # 3. Scale features
    X_scaled, scaler = scale_features(X)

    # 4. Train-test split
    X_train, X_test, y_train, y_test = split_data(X_scaled, y)

    # 5. Handle imbalance using SMOTE
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    print("Before SMOTE:", y_train.value_counts())
    print("After SMOTE:", y_train_res.value_counts())

    # 6. Model training
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_res, y_train_res)

    # 7. Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # 8. Evaluation
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("\nROC-AUC Score:", roc_auc_score(y_test, y_prob))

    # 9. Save model + scaler
    joblib.dump(model, "models/fraud_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    print("\nModel saved successfully!")


if __name__ == "__main__":
    train()