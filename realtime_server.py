# realtime_server.py
import socket
import pickle
import joblib
import numpy as np

from utilities import load_datasets

# Load scaler and model trained earlier
scaler = joblib.load("scaler.pkl")
model = joblib.load("rf_model.pkl")


def main():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("localhost", 9999))
    server.listen(1)

    print("IDS Server listening on port 9999...")

    while True:
        client, addr = server.accept()
        print(f"Connection from {addr}")

        data = client.recv(4096)
        features = pickle.loads(data)  # should be a 1D list/array of feature values

        features = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features)

        pred = model.predict(features_scaled)[0]
        label = "normal" if pred == 0 else "attack"

        client.send(label.encode("utf-8"))
        client.close()
        print(f"Processed connection: prediction = {label}")


if __name__ == "__main__":
    main()
