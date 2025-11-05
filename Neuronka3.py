# python
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, ConfusionMatrixDisplay
from torch.utils.data import TensorDataset, DataLoader, random_split
import pandas as pd
from Classificator import one_hot_encode, dataframe_to_floats, remove_outliers_iqr
from csv_stats import read_csv
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


class EarlyStopping:
    def __init__(self, patience=8, min_delta=1e-4, restore_best=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best = restore_best
        self.best_loss = np.inf
        self.best_state = None
        self.counter = 0
        self.early_stop = False

    def step(self, val_loss, model):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            # store a CPU copy of the best state dict
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best and self.best_state is not None:
                    model.load_state_dict(self.best_state)
        return self.early_stop


if __name__ == "__main__":
    raw_data = read_csv('zadanie1-data.csv')
    df = pd.DataFrame(raw_data)

    # Remove euribor3m column because 50% of values are missing
    df = df.drop('euribor3m', axis=1)
    df = df.drop('duration', axis=1)
    df = df.drop('pdays', axis=1)
    df = df.drop('day_of_week', axis=1)
    #df = df.drop('previous', axis=1)

    # One hot encode for categorical columns
    df = one_hot_encode(df, ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month',  'poutcome', 'subscribed'])
    # all object columns to float
    df = dataframe_to_floats(df)
    # remove rows with missing values
    df_clean = df.dropna()


    # remove outliers
    df_clean = remove_outliers_iqr(df_clean, [ 'age', 'campaign', 'cons.conf.idx', 'cons.price.idx', 'emp.var.rate','nr.employed'])


    X = df_clean.drop('subscribed_yes', axis=1)
    X = X.drop('subscribed_no', axis=1)
    Y = df_clean['subscribed_yes']

    # prepare numpy arrays
    X_arr = X.values.astype(np.float32)
    y_arr = Y.values.astype(np.int64)

    # train/test split (20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X_arr, y_arr, test_size=0.20, stratify=y_arr, random_state=60
    )

    # scale features (fit on train only)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # torch datasets / dataloaders with internal validation split (10% of train)
    torch.manual_seed(60)
    train_tensor = torch.from_numpy(X_train_s)
    train_labels = torch.from_numpy(y_train)
    dataset = TensorDataset(train_tensor, train_labels)

    val_ratio = 0.1
    val_size = int(len(dataset) * val_ratio)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    batch_size = 64
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test_s), torch.from_numpy(y_test)), batch_size=batch_size,
                             shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    # model: MLP returning a single logit

    class MLP(nn.Module):
        def __init__(self, input_dim, dropout=0.4, act='leaky'):
            super().__init__()
            # choose activation
            if act == 'leaky':
                act_fn = nn.LeakyReLU(0.01)
            elif act == 'gelu':
                act_fn = nn.GELU()
            elif act == 'relu':
                act_fn = nn.ReLU()
            elif act == 'silu':  # swish
                act_fn = nn.SiLU()
            elif act == 'elu':
                act_fn = nn.ELU()
            elif act == 'selu':
                act_fn = nn.SELU()
            else:
                act_fn = nn.ReLU()

            self.net = nn.Sequential(
                nn.Linear(input_dim, 64),
                act_fn,
                nn.Dropout(dropout),
                nn.Linear(64, 32),
                act_fn,
                nn.Dropout(dropout),
                nn.Linear(32, 16),
                act_fn,
                nn.Dropout(dropout),
                nn.Linear(16, 8),
                act_fn,
                nn.Dropout(dropout),
                nn.Linear(8, 1),
              # raw logit for BCEWithLogitsLoss
            )

        def forward(self, x):
            return self.net(x).squeeze(-1)


    model = MLP(input_dim=X_train_s.shape[1], dropout=0.2, act='gelu').to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=4e-5, weight_decay=1e-4)

    # training loop with EarlyStopping
    epochs = 200
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    early_stopper = EarlyStopping(patience=10, min_delta=1e-5, restore_best=True)
    stopped_epoch = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb.float())
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).long()
            correct += (preds == yb).sum().item()
            total += xb.size(0)

        train_loss = running_loss / total
        train_acc = correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # validation
        model.eval()
        v_loss = 0.0
        v_correct = 0
        v_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = loss_fn(logits, yb.float())
                v_loss += loss.item() * xb.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).long()
                v_correct += (preds == yb).sum().item()
                v_total += xb.size(0)
        val_loss = v_loss / v_total
        val_acc = v_correct / v_total
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        # EarlyStopping step
        if early_stopper.step(val_loss, model):
            stopped_epoch = epoch
            print(f"Early stopping at epoch {epoch}. Restored best model (val_loss={early_stopper.best_loss:.4f}).")
            break

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
            )

    # if training completed without triggering early stop but best_state exists, optionally restore best
    if early_stopper.best_state is not None and stopped_epoch is None and early_stopper.restore_best:
        model.load_state_dict(early_stopper.best_state)

    used_epochs = len(train_losses)

    # plot training curves and mark early stop epoch if any
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='train loss')
    plt.plot(val_losses, label='val loss')
    if stopped_epoch is not None:
        plt.axvline(stopped_epoch - 1, color='red', linestyle='--', label='early stop')
    plt.title('Loss')
    plt.xlabel('epoch')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='train acc')
    plt.plot(val_accs, label='val acc')
    if stopped_epoch is not None:
        plt.axvline(stopped_epoch - 1, color='red', linestyle='--')
    plt.title('Accuracy')
    plt.xlabel('epoch')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Evaluate on full train and test sets
    model.eval()
    with torch.no_grad():
        X_train_full = torch.from_numpy(X_train_s).to(device)
        y_train_full = torch.from_numpy(y_train).to(device)
        train_logits = model(X_train_full)
        train_probs = torch.sigmoid(train_logits).cpu().numpy()
        train_preds = (train_probs >= 0.5).astype(int)

        X_test_t = torch.from_numpy(X_test_s).to(device)
        y_test_t = torch.from_numpy(y_test).to(device)
        test_logits = model(X_test_t)
        test_probs = torch.sigmoid(test_logits).cpu().numpy()
        test_preds = (test_probs >= 0.5).astype(int)

    # print accuracies and classification report
    train_acc_final = accuracy_score(y_train, train_preds)
    test_acc_final = accuracy_score(y_test, test_preds)
    print(f"Final train accuracy: {train_acc_final:.4f}")
    print(f"Final test accuracy: {test_acc_final:.4f}")
    print("\nClassification report (test):")
    print(classification_report(y_test, test_preds, digits=4))

    # confusion matrices (train and test)
    cm_train = confusion_matrix(y_train, train_preds)
    cm_test = confusion_matrix(y_test, test_preds)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ConfusionMatrixDisplay(cm_train).plot(ax=axes[0], cmap='Blues', values_format='d')
    axes[0].set_title('Train Confusion Matrix')
    ConfusionMatrixDisplay(cm_test).plot(ax=axes[1], cmap='Blues', values_format='d')
    axes[1].set_title('Test Confusion Matrix')
    plt.tight_layout()
    plt.show()
