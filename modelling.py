import os
import sys
import pandas as pd
import numpy as np
import socket
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Izinkan FileStore backend pada MLflow versi terbaru
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

def setup_mlflow_tracking():
    """
    Mengatur MLflow Tracking URI secara fleksibel.
    Prioritas 1: Server MLflow lokal (http://127.0.0.1:5000/)
    Fallback   : Direktori lokal (file:./mlruns) jika server HTTP tidak aktif.
    """
    if "MLFLOW_RUN_ID" in os.environ:
        return

    remote_host = "127.0.0.1"
    remote_port = 5000
    remote_uri = f"http://{remote_host}:{remote_port}/"
    fallback_uri = "file:./mlruns"
    
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.5)
    result = sock.connect_ex((remote_host, remote_port))
    sock.close()
    
    if result == 0:
        print(f"[INFO] Terhubung ke Server MLflow Tracking lokal: {remote_uri}")
        mlflow.set_tracking_uri(remote_uri)
    else:
        print(f"[WARN] Server MLflow local {remote_uri} tidak aktif. Menggunakan Fallback Tracking URI: {fallback_uri}")
        mlflow.set_tracking_uri(fallback_uri)

def train_and_eval():
    data_path = "iris_preprocessed.csv"
    print(f"[INFO] Membaca dataset dari: {data_path}")
    df = pd.read_csv(data_path)
    
    X = df.drop(columns=['Species'])
    y = df['Species']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("[INFO] Melatih model RandomForestClassifier...")
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print("\n=== HASIL EVALUASI MODEL (CI WORKFLOW) ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print("==========================================")
    
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision", prec)
    mlflow.log_metric("recall", rec)
    mlflow.log_metric("f1_score", f1)

def main():
    print("=== MEMBANGUN MODEL & MLFLOW TRACKING ===")
    setup_mlflow_tracking()
    
    if "MLFLOW_RUN_ID" not in os.environ:
        mlflow.set_experiment("Iris_Classification_Belva")
    
    mlflow.autolog()
    
    active_run = mlflow.active_run()
    if active_run:
        train_and_eval()
        print(f"[SUCCESS] Model berhasil dilatih pada Active MLflow Run ID: {active_run.info.run_id}")
    else:
        with mlflow.start_run(run_name="Random_Forest_Iris_CI") as run:
            train_and_eval()
            print(f"[SUCCESS] Model berhasil dilatih pada MLflow Run ID: {run.info.run_id}")

if __name__ == "__main__":
    main()
