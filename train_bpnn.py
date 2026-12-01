"""
Back-propagation neural network (NumPy only) for wall-following robot navigation.

Predicts the robot's movement command (4 classes) from 24 ultrasound sensor readings.
The network (24 inputs -> hidden sigmoid layer -> 4 sigmoid outputs) is written from
scratch: forward pass, back-propagation and weight updates are all done with NumPy.
scikit-learn is used only for scaling, splitting and evaluation.

Usage:
    python train_bpnn.py --data data/sensor_readings_24.data
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")  # save figures to file; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def sigmoid(x):
    """Activation f(z) = 1 / (1 + exp(-z))."""
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_derivative(a):
    """Derivative of the sigmoid, given the *already activated* value a = f(z)."""
    return a * (1.0 - a)


class BPNNClassifier:
    """One-hidden-layer back-propagation network trained with batch gradient descent."""

    def __init__(self, input_size, hidden_size, output_size, learning_rate):
        self.alpha = learning_rate
        self.loss_history = []

        # Xavier/Glorot uniform initialisation keeps early sigmoid activations out of saturation.
        limit_v = np.sqrt(6 / (input_size + hidden_size))
        limit_w = np.sqrt(6 / (hidden_size + output_size))
        self.v = np.random.uniform(-limit_v, limit_v, (input_size, hidden_size))   # input -> hidden
        self.w = np.random.uniform(-limit_w, limit_w, (hidden_size, output_size))  # hidden -> output
        self.v_bias = np.zeros((1, hidden_size))
        self.w_bias = np.zeros((1, output_size))

    def _forward(self, X):
        z = sigmoid(X @ self.v + self.v_bias)
        y_out = sigmoid(z @ self.w + self.w_bias)
        return z, y_out

    def train(self, X, y, epochs):
        n = X.shape[0]
        for epoch in range(epochs):
            # I. Feed-forward
            z, y_out = self._forward(X)

            # II. Back-propagate the error (squared-error loss with sigmoid outputs)
            delta_k = (y - y_out) * sigmoid_derivative(y_out)
            delta_j = (delta_k @ self.w.T) * sigmoid_derivative(z)

            # III. Update weights using the gradient averaged over all training samples
            self.w += self.alpha * (z.T @ delta_k) / n
            self.w_bias += self.alpha * delta_k.sum(axis=0, keepdims=True) / n
            self.v += self.alpha * (X.T @ delta_j) / n
            self.v_bias += self.alpha * delta_j.sum(axis=0, keepdims=True) / n

            loss = float(np.mean((y - y_out) ** 2))
            self.loss_history.append(loss)
            if epoch % 500 == 0:
                print(f"Epoch {epoch:5d}  MSE {loss:.5f}")

    def predict(self, X):
        _, y_out = self._forward(X)
        return np.argmax(y_out, axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/sensor_readings_24.data")
    ap.add_argument("--hidden", type=int, default=60)
    ap.add_argument("--lr", type=float, default=4.0)
    ap.add_argument("--epochs", type=int, default=5000)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    # 1. Load: 24 sensor columns + class label
    data = pd.read_csv(args.data, header=None)
    X = data.iloc[:, :-1].values
    labels = data.iloc[:, -1].values

    # 2. Split first, then scale using training statistics only (avoids test-set leakage)
    X_train, X_test, lab_train, lab_test = train_test_split(
        X, labels, test_size=args.test_size, random_state=args.seed, stratify=labels
    )
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    encoder = OneHotEncoder(sparse_output=False).fit(lab_train.reshape(-1, 1))
    y_train = encoder.transform(lab_train.reshape(-1, 1))
    classes = list(encoder.categories_[0])
    y_test_idx = np.array([classes.index(c) for c in lab_test])

    # 3. Train
    net = BPNNClassifier(X_train.shape[1], args.hidden, len(classes), args.lr)
    print(f"Training {X_train.shape[1]}-{args.hidden}-{len(classes)} network on {len(X_train)} samples")
    net.train(X_train, y_train, args.epochs)

    # 4. Evaluate
    pred = net.predict(X_test)
    acc = float(np.mean(pred == y_test_idx))
    report = classification_report(y_test_idx, pred, target_names=classes)
    cm = confusion_matrix(y_test_idx, pred)
    text = (
        f"Test accuracy: {acc * 100:.2f}%  "
        f"(hidden={args.hidden}, lr={args.lr}, epochs={args.epochs}, seed={args.seed})\n\n"
        f"{report}\nConfusion matrix (rows = true, cols = predicted; order: {classes})\n{cm}\n"
    )
    print("\n" + text)
    with open(os.path.join(args.out, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    # 5. Learning curve
    plt.figure(figsize=(8, 4))
    plt.plot(net.loss_history, color="tab:blue")
    plt.title("BPNN learning curve")
    plt.xlabel("Epoch")
    plt.ylabel("Training MSE")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "learning_curve.png"), dpi=150)


if __name__ == "__main__":
    main()
