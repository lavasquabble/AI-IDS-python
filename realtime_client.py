# realtime_client.py
import socket
import pickle
from utilities import load_datasets


def main():
    _, test_df = load_datasets()
    feature_cols = [c for c in test_df.columns if c not in ["attack_type", "binary_label"]]

    # Pick a random sample row
    sample_row = test_df.sample(1, random_state=42)[feature_cols].values.flatten().tolist()
    print("Sending sample features:", sample_row[:5], "...")

    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client.connect(("localhost", 9999))

    client.send(pickle.dumps(sample_row))

    prediction = client.recv(1024).decode("utf-8")
    print("Server prediction:", prediction)

    client.close()


if __name__ == "__main__":
    main()
