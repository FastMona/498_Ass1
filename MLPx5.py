import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import time


# ============================
# MLP Architectures (easily modifiable)
# ============================

MLP_ARCHITECTURES = {
    "MLP_1": [],                        
    "MLP_2": [],
    "MLP_3": [],
    "MLP_4": [64, 64],                          
    "MLP_5": [64, 128, 64],                  
}


# ============================
# MLP Training Hyperparameters (easily modifiable)
# ============================

MLP_PARAMS = {
    "epochs":     100,
    "optimizer":  "adam",       # adam | sgd
    "lr":         0.001,
    "activation": "leaky_relu", # leaky_relu | relu | tanh
}

APP_FIG_SIZE = (14, 5)


def get_best_device():
    """Return the torch device used by this project."""
    return torch.device("cpu")


def _model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


class MLP(nn.Module):
    """
    Flexible Multi-Layer Perceptron that supports 0-5 hidden layers.

    Parameters:
    -----------
    hidden_layers : list
        List of hidden layer sizes (e.g., [128, 128, 64])
        Length can be 0 to 5; [] means no hidden layers
    input_size : int
        Input dimension (default 2 for 2D coordinates)
    output_size : int
        Output dimension (default 1 for binary classification)
    activation : str
        Hidden-layer activation: "relu", "tanh", or "leaky_relu" (default "leaky_relu")
    """
    def __init__(self, hidden_layers, input_size=2, output_size=1, activation="leaky_relu"):
        super(MLP, self).__init__()

        # Validate hidden layers
        if not isinstance(hidden_layers, list):
            raise ValueError("hidden_layers must be a list")
        if len(hidden_layers) > 5:
            raise ValueError("Maximum 5 hidden layers supported")

        activation_name = str(activation).lower()
        activation_map = {
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
            "leaky_relu": nn.LeakyReLU,
        }
        if activation_name not in activation_map:
            raise ValueError("activation must be 'relu', 'tanh', or 'leaky_relu'")

        # Build layers
        layers = []
        prev_size = input_size

        # Hidden layers
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(activation_map[activation_name]())
            prev_size = hidden_size

        # Output layer (logits for BCEWithLogitsLoss)
        layers.append(nn.Linear(prev_size, output_size))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def prepare_data(data_points, test_split=0.2, val_split=0.2, batch_size=32):
    """
    Prepare data for training with 3-way split: train/validation/test.

    Parameters:
    -----------
    data_points : list of tuples
        Output from region data generation
    test_split : float
        Fraction of data for testing (default 0.2, i.e., 20%)
    val_split : float
        Fraction of REMAINING data for validation after test split (default 0.2, i.e., 20% of 80% = 16%)
        Results in: 64% train, 16% validation, 20% test
    batch_size : int
        Batch size for DataLoader

    Returns:
    --------
    train_loader, val_loader, test_loader : DataLoader objects
    """
    # Extract x, y, and labels
    x_data = np.array([[x, y] for x, y, _ in data_points], dtype=np.float32)
    y_data = np.array([label for _, _, label in data_points], dtype=np.float32).reshape(-1, 1)

    # Convert to tensors
    x_tensor = torch.from_numpy(x_data)
    y_tensor = torch.from_numpy(y_data)

    # Split into train+val and test
    n_samples = len(data_points)
    n_test = int(n_samples * test_split)
    n_trainval = n_samples - n_test

    indices = np.random.permutation(n_samples)
    trainval_indices = indices[:n_trainval]
    test_indices = indices[n_trainval:]

    # Further split trainval into train and validation
    n_val = int(n_trainval * val_split)
    n_train = n_trainval - n_val

    train_indices = trainval_indices[:n_train]
    val_indices = trainval_indices[n_train:]

    train_dataset = TensorDataset(x_tensor[train_indices], y_tensor[train_indices])
    val_dataset = TensorDataset(x_tensor[val_indices], y_tensor[val_indices])
    test_dataset = TensorDataset(x_tensor[test_indices], y_tensor[test_indices])

    use_pin_memory = False
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=use_pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=use_pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=use_pin_memory)

    return train_loader, val_loader, test_loader


def train_model(model, train_loader, val_loader, test_loader, epochs=100, lr=0.001, patience=5, verbose=True, optimizer_type="adam"):
    """
    Train an MLP model with validation set for early stopping.

    Parameters:
    -----------
    model : nn.Module
        The model to train
    train_loader : DataLoader
        Training data loader (~64% of data with default split)
    val_loader : DataLoader
        Validation data loader (~16% of data with default split, used for early stopping)
    test_loader : DataLoader
        Testing data loader (20% of data, for final evaluation)
    epochs : int
        Number of training epochs
    lr : float
        Learning rate
    patience : int
        Early stopping patience (epochs without improvement before stopping)
    verbose : bool
        Print progress

    Returns:
    --------
    model : trained model
    train_losses : list of training losses
    val_losses : list of validation losses
    test_losses : list of test losses
    train_time_ms : float
        Elapsed time used for training in milliseconds
    """
    device = get_best_device()
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    if optimizer_type == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_type == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr)
    else:
        raise ValueError("optimizer_type must be 'adam' or 'sgd'")

    train_losses = []
    val_losses = []
    test_losses = []
    val_f1s = []
    test_f1s = []

    # Early stopping parameters (using validation set)
    best_val_loss = float('inf')
    best_model_state = None
    best_epoch = 0
    patience_counter = 0

    start_time = time.perf_counter()

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        # Validation phase (for early stopping)
        model.eval()
        val_loss = 0.0
        val_tp = val_fp = val_fn = 0
        with torch.inference_mode():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                outputs = model(x_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
            probs = torch.sigmoid(outputs)
            predicted = (probs > 0.5).float()
            val_tp += int(((predicted == 1) & (y_batch == 1)).sum().item())
            val_fp += int(((predicted == 1) & (y_batch == 0)).sum().item())
            val_fn += int(((predicted == 0) & (y_batch == 1)).sum().item())

        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        val_precision = val_tp / (val_tp + val_fp) if (val_tp + val_fp) > 0 else 0.0
        val_recall = val_tp / (val_tp + val_fn) if (val_tp + val_fn) > 0 else 0.0
        val_f1 = (2 * val_precision * val_recall / (val_precision + val_recall)) if (val_precision + val_recall) > 0 else 0.0
        val_f1s.append(val_f1)

        # Early stopping check based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        # Test phase (final evaluation)
        test_loss = 0.0
        test_tp = test_fp = test_fn = 0
        with torch.inference_mode():
            for x_batch, y_batch in test_loader:
                x_batch = x_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                outputs = model(x_batch)
                loss = criterion(outputs, y_batch)
                test_loss += loss.item()
            probs = torch.sigmoid(outputs)
            predicted = (probs > 0.5).float()
            test_tp += int(((predicted == 1) & (y_batch == 1)).sum().item())
            test_fp += int(((predicted == 1) & (y_batch == 0)).sum().item())
            test_fn += int(((predicted == 0) & (y_batch == 1)).sum().item())

        test_loss /= len(test_loader)
        test_losses.append(test_loss)
        test_precision = test_tp / (test_tp + test_fp) if (test_tp + test_fp) > 0 else 0.0
        test_recall = test_tp / (test_tp + test_fn) if (test_tp + test_fn) > 0 else 0.0
        test_f1 = (2 * test_precision * test_recall / (test_precision + test_recall)) if (test_precision + test_recall) > 0 else 0.0
        test_f1s.append(test_f1)

        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{epochs} - Train: {train_loss:.4f}, Val: {val_loss:.4f}, Test: {test_loss:.4f}")

        # Stop if validation loss hasn't improved
        if patience_counter >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch + 1} (best epoch: {best_epoch + 1}, Val Loss: {best_val_loss:.4f})")
            break

    train_time_ms = (time.perf_counter() - start_time) * 1000.0

    if verbose:
        train_time_s = train_time_ms / 1000.0
        print(f"Training time: {train_time_s:.2f} s")

    # Restore best model state
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        # Truncate loss lists to best epoch
        train_losses = train_losses[:best_epoch + 1]
        val_losses = val_losses[:best_epoch + 1]
        test_losses = test_losses[:best_epoch + 1]
        val_f1s = val_f1s[:best_epoch + 1]
        test_f1s = test_f1s[:best_epoch + 1]

    model.val_f1s = val_f1s
    model.test_f1s = test_f1s

    return model, train_losses, val_losses, test_losses, train_time_ms


def confusion_counts(model, test_loader):
    """Return confusion counts (TN, FP, FN, TP) on the test set."""
    model.eval()
    device = _model_device(model)
    tn = fp = fn = tp = 0
    with torch.inference_mode():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            logits = model(x_batch)
            probs = torch.sigmoid(logits)
            predicted = (probs > 0.5).float()
            tn += ((predicted == 0) & (y_batch == 0)).sum().item()
            fp += ((predicted == 1) & (y_batch == 0)).sum().item()
            fn += ((predicted == 0) & (y_batch == 1)).sum().item()
            tp += ((predicted == 1) & (y_batch == 1)).sum().item()
    return tn, fp, fn, tp


def predict(model, x, y):
    """
    Predict class for a single point.

    Parameters:
    -----------
    model : nn.Module
        Trained model
    x, y : float
        Coordinates of the point

    Returns:
    --------
    prediction : 0 (C1) or 1 (C2)
    confidence : float between 0 and 1
    """
    model.eval()
    device = _model_device(model)
    with torch.inference_mode():
        input_tensor = torch.tensor([[x, y]], dtype=torch.float32, device=device)
        output = torch.sigmoid(model(input_tensor)).item()

    prediction = 1 if output > 0.5 else 0
    confidence = output if prediction == 1 else (1 - output)

    return prediction, confidence


def evaluate_model(model, test_loader):
    """
    Evaluate model on test set and return accuracy.

    Parameters:
    -----------
    model : nn.Module
        Trained model
    test_loader : DataLoader
        Testing data loader

    Returns:
    --------
    accuracy : float between 0 and 1
    """
    model.eval()
    device = _model_device(model)
    correct = 0
    total = 0

    with torch.inference_mode():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            logits = model(x_batch)
            probs = torch.sigmoid(logits)
            predicted = (probs > 0.5).float()
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

    return correct / total


def plot_learning_curves(train_histories, title="Learning Curves", fig=None, block=True):
    """
    Plot learning curves (train loss vs epochs) for one or more models.

    Parameters:
    -----------
    train_histories : dict
        {model_name: {"train_losses": [...], "test_losses": [...]}}
    title : str
        Plot title
    """
    if not train_histories:
        return None

    if fig is None or not plt.fignum_exists(fig.number):
        fig = plt.figure(figsize=APP_FIG_SIZE)
    else:
        fig.clf()
        fig.set_size_inches(*APP_FIG_SIZE, forward=True)
        plt.figure(fig.number)
    for model_name, history in train_histories.items():
        train_losses = history.get("train_losses", [])
        if train_losses:
            epochs = range(1, len(train_losses) + 1)
            # Get architecture from MLP_ARCHITECTURES dictionary
            arch = MLP_ARCHITECTURES.get(model_name, [])
            plt.plot(epochs, train_losses, label=f"{arch}")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if block:
        plt.show(block=True)
    else:
        plt.show(block=False)
        plt.pause(0.001)
    return fig


__all__ = [
    "MLP_ARCHITECTURES",
    "MLP_PARAMS",
    "MLP",
    "get_best_device",
    "prepare_data",
    "train_model",
    "predict",
    "evaluate_model",
    "confusion_counts",
    "plot_learning_curves",
]
