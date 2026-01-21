import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# -----------------------------
# Model functions
# -----------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def predict_proba(X_np, w, b):
    return sigmoid(X_np @ w + b)


def binary_cross_entropy(y, y_hat, eps=1e-15):
    y_hat = np.clip(y_hat, eps, 1 - eps)
    return -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))


def compute_gradients(X, y, y_hat):
    n = X.shape[0]
    error = y_hat - y
    dw = (X.T @ error) / n
    db = np.sum(error) / n
    return dw, db


def gradient_step(w, b, dw, db, lr):
    w = w - lr * dw
    b = b - lr * db
    return w, b


def train_logreg(X, y, lr=0.1, epochs=300):
    n_features = X.shape[1]
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0
    losses = []

    for epoch in range(epochs):
        y_hat = predict_proba(X, w, b)
        loss = binary_cross_entropy(y, y_hat)
        losses.append(float(loss))

        dw, db = compute_gradients(X, y, y_hat)
        w, b = gradient_step(w, b, dw, db, lr)

        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs} | loss={loss:.4f}")

    return w, b, losses


def confusion_matrix_binary(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tp, tn, fp, fn


def precision_recall_f1(y_true, y_pred):
    tp, tn, fp, fn = confusion_matrix_binary(y_true, y_pred)
    precision = tp / (tp + fp + 1e-15)
    recall = tp / (tp + fn + 1e-15)
    f1 = 2 * precision * recall / (precision + recall + 1e-15)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-15)
    return accuracy, precision, recall, f1


def roc_auc_score_manual(y_true, y_scores, num_thresholds=200):
    thresholds = np.linspace(0, 1, num_thresholds)
    tprs = []
    fprs = []

    for t in thresholds:
        y_pred = (y_scores >= t).astype(int)
        tp, tn, fp, fn = confusion_matrix_binary(y_true, y_pred)
        tpr = tp / (tp + fn + 1e-15)
        fpr = fp / (fp + tn + 1e-15)
        tprs.append(tpr)
        fprs.append(fpr)

    fprs = np.array(fprs)
    tprs = np.array(tprs)
    order = np.argsort(fprs)

    # numpy >= 2.0 uses trapezoid()
    return float(np.trapezoid(tprs[order], fprs[order]))


def find_best_threshold(y_true, y_scores):
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.1, 0.9, 81):
        y_pred = (y_scores >= t).astype(int)
        _, _, _, f1 = precision_recall_f1(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, float(best_f1)


# -----------------------------
# Main
# -----------------------------
def main():
    csv_path = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

    df = pd.read_csv(csv_path)

    # Fix TotalCharges
    df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)
    df["TotalCharges"] = df["TotalCharges"].astype(float)
    df = df.dropna(subset=["TotalCharges"])

    # Target encoding
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

    # Drop ID
    df = df.drop(columns=["customerID"])

    # One-hot encode
    df_encoded = pd.get_dummies(df, drop_first=True)

    X = df_encoded.drop(columns=["Churn"])
    y = df_encoded["Churn"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale numeric
    scaler = StandardScaler()
    num_features = ["tenure", "MonthlyCharges", "TotalCharges"]
    X_train[num_features] = scaler.fit_transform(X_train[num_features])
    X_test[num_features] = scaler.transform(X_test[num_features])

    # Convert to numpy float
    X_train_np = X_train.astype(np.float64).to_numpy()
    X_test_np = X_test.astype(np.float64).to_numpy()
    y_train_np = y_train.to_numpy().astype(np.float64)
    y_test_np = y_test.to_numpy().astype(np.float64)

    # Train
    w_tr, b_tr, _ = train_logreg(X_train_np, y_train_np, lr=0.1, epochs=300)

    # Evaluate with default 0.5
    y_proba_test = predict_proba(X_test_np, w_tr, b_tr)
    y_pred_test = (y_proba_test >= 0.5).astype(int)

    tp, tn, fp, fn = confusion_matrix_binary(y_test_np.astype(int), y_pred_test)
    acc, prec, rec, f1 = precision_recall_f1(y_test_np.astype(int), y_pred_test)

    auc = roc_auc_score_manual(y_test_np.astype(int), y_proba_test)
    best_t, best_f1 = find_best_threshold(y_test_np.astype(int), y_proba_test)

    print("\n--- Test metrics (threshold=0.5) ---")
    print(f"Confusion (tp, tn, fp, fn): {tp}, {tn}, {fp}, {fn}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1:        {f1:.4f}")

    print("\n--- ROC-AUC / Best threshold ---")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Best threshold (by F1): {best_t:.2f}")
    print(f"Best F1: {best_f1:.4f}")

    # Export artifacts
    feature_columns = X_train.columns.tolist()

    np.savez(
        "model_artifacts.npz",
        w=w_tr,
        b=float(b_tr),
        threshold=float(best_t),
    )

    with open("columns.json", "w") as f:
        json.dump(feature_columns, f)

    joblib.dump(scaler, "scaler.joblib")

    print("\nSaved artifacts: model_artifacts.npz, columns.json, scaler.joblib")


if __name__ == "__main__":
    main()