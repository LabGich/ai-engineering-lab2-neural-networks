
"""Train a basic neural network using PyTorch."""

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class NeuralNetwork(nn.Module):
    """A simple feedforward binary classification network."""

    def __init__(self, input_size: int = 2) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),

            nn.Linear(16, 16),
            nn.ReLU(),

            nn.Linear(16, 2),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def create_datasets():
    """Generate data and split it into train, validation and test sets."""

    X, y = make_moons(
        n_samples=1000,
        noise=0.20,
        random_state=RANDOM_STATE,
    )

    # First split: 70% training, 30% temporary data.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Second split: 15% validation, 15% testing.
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    # Fit the scaler using training data only.
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    def to_tensors(features, labels):
        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long),
        )

    X_train, y_train = to_tensors(X_train, y_train)
    X_val, y_val = to_tensors(X_val, y_val)
    X_test, y_test = to_tensors(X_test, y_test)

    training_dataset = TensorDataset(X_train, y_train)

    training_loader = DataLoader(
        training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    return training_loader, (X_val, y_val), (X_test, y_test), scaler


def evaluate(model, features, labels, loss_function, device):
    """Evaluate the model without calculating gradients."""

    model.eval()

    with torch.no_grad():
        features = features.to(device)
        labels = labels.to(device)

        logits = model(features)
        loss = loss_function(logits, labels)

        predictions = logits.argmax(dim=1)

        accuracy = (
            (predictions == labels).float().mean().item()
        )

    return loss.item(), accuracy


def main() -> None:
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    training_loader, validation_data, test_data, scaler = (
        create_datasets()
    )

    X_val, y_val = validation_data
    X_test, y_test = test_data

    model = NeuralNetwork().to(device)

    loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # Training loop.
    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0.0

        for features, labels in training_loader:
            features = features.to(device)
            labels = labels.to(device)

            # Clear gradients from the previous batch.
            optimizer.zero_grad()

            # Forward propagation.
            predictions = model(features)

            # Calculate loss.
            loss = loss_function(predictions, labels)

            # Backpropagation.
            loss.backward()

            # Update model parameters.
            optimizer.step()

            total_loss += loss.item() * features.size(0)

        average_loss = total_loss / len(training_loader.dataset)

        if (epoch + 1) % 20 == 0:
            val_loss, val_accuracy = evaluate(
                model,
                X_val,
                y_val,
                loss_function,
                device,
            )

            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Training Loss: {average_loss:.4f} | "
                f"Validation Loss: {val_loss:.4f} | "
                f"Validation Accuracy: {val_accuracy:.4f}"
            )

    # Final evaluation on the untouched test dataset.
    model.eval()

    with torch.no_grad():
        test_logits = model(X_test.to(device))
        test_predictions = (
            test_logits.argmax(dim=1).cpu().numpy()
        )

    actual_labels = y_test.numpy()

    print("\nFinal Test Accuracy:")
    print(accuracy_score(actual_labels, test_predictions))

    print("\nClassification Report:")
    print(
        classification_report(
            actual_labels,
            test_predictions,
            zero_division=0,
        )
    )

    # Save model weights and the fitted preprocessing scaler.
    torch.save(
        model.state_dict(),
        MODEL_DIR / "neural_network.pth",
    )

    joblib.dump(
        scaler,
        MODEL_DIR / "feature_scaler.joblib",
    )

    print("\nModel and scaler saved successfully.")


if __name__ == "__main__":
    main()
