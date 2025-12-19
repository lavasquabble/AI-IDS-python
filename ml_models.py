# ml_models.py
from utilities import load_datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import joblib


def prepare_data():
    train_df, test_df = load_datasets()

    feature_cols = [c for c in train_df.columns if c not in ["attack_type", "binary_label"]]

    X_train = train_df[feature_cols]
    y_train = train_df["binary_label"]

    X_test = test_df[feature_cols]
    y_test = test_df["binary_label"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save scaler for real-time IDS
    joblib.dump(scaler, "scaler.pkl")

    return X_train_scaled, X_test_scaled, y_train, y_test

#training the model
def train_random_forest(X_train, y_train):
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    joblib.dump(rf, "rf_model.pkl")
    return rf

#Training the SVM model
def train_svm(X_train, y_train):
    svm = SVC(kernel="rbf", probability=True, random_state=42)
    svm.fit(X_train, y_train)
    joblib.dump(svm, "svm_model.pkl")
    return svm


def main():
    X_train, X_test, y_train, y_test = prepare_data()

    print("Training Random Forest...")
    rf = train_random_forest(X_train, y_train)
    rf_pred = rf.predict(X_test)
    print("\nRandom Forest Classification Report:")
    print(classification_report(y_test, rf_pred, target_names=["normal", "attack"]))

    print("\nTraining SVM...")
    svm = train_svm(X_train, y_train)
    svm_pred = svm.predict(X_test)
    print("\nSVM Classification Report:")
    print(classification_report(y_test, svm_pred, target_names=["normal", "attack"]))


if __name__ == "__main__":
    main()
