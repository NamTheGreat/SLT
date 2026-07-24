"""
Training pipeline with: class weighting, gradient clipping, early stopping,
landmark augmentation, and proper train/val/test split.
"""

import os
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import LabelEncoder

from model import SignLSTM


# ==================== CONFIG ====================
SEQ_LEN = 30
INPUT_DIM = 225
HIDDEN_DIM = 128
N_LAYERS = 2
DROPOUT = 0.4
BATCH_SIZE = 32
LR = 1e-3
EPOCHS = 200
PATIENCE = 15
CLIP_NORM = 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))


# ==================== AUGMENTATION ====================
class LandmarkAugmenter:
    """Apply random perturbations to landmark sequences."""
    def __init__(self, noise_std=0.02, scale_range=(0.92, 1.08), rot_deg=5.0):
        self.noise_std = noise_std
        self.scale_range = scale_range
        self.rot_rad = np.deg2rad(rot_deg)

    def __call__(self, seq: np.ndarray) -> np.ndarray:
        # seq: (30, 225)
        aug = seq.copy()

        # Gaussian noise
        aug += np.random.normal(0, self.noise_std, aug.shape)

        # Global scale
        scale = np.random.uniform(*self.scale_range)
        aug *= scale

        # Small 2D rotation on hands (x,y plane, ignore z)
        def rotate_hand(hand_flat):
            h = hand_flat.reshape(21, 3)
            angle = np.random.uniform(-self.rot_rad, self.rot_rad)
            c, s = np.cos(angle), np.sin(angle)
            rot = np.array([[c, -s], [s, c]])
            h[:, :2] = h[:, :2] @ rot.T
            return h.flatten()

        for t in range(aug.shape[0]):
            aug[t, 99:162] = rotate_hand(aug[t, 99:162])
            aug[t, 162:225] = rotate_hand(aug[t, 162:225])

        return aug


# ==================== DATASET ====================
class SignDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.augment = augment
        self.aug = LandmarkAugmenter() if augment else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].numpy()
        if self.augment and np.random.rand() < 0.5:
            x = self.aug(x)
        return torch.tensor(x, dtype=torch.float32), self.y[idx]


# ==================== EARLY STOPPING ====================
class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


# ==================== TRAINING ====================
def train(data_dir="data/processed", model_dir="model"):
    os.makedirs(model_dir, exist_ok=True)

    X_path = os.path.join(data_dir, "X.npy")
    y_path = os.path.join(data_dir, "y.npy")

    if not os.path.exists(X_path) or not os.path.exists(y_path):
        raise FileNotFoundError(f"Missing dataset files at {data_dir}. Run extract_landmarks.py first.")

    X = np.load(X_path)
    y = np.load(y_path)
    n_classes = len(np.unique(y))

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    with open(os.path.join(model_dir, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)

    # Stratified split: 70/15/15
    if len(y_enc) < 10:
        X_train, y_train = X, y_enc
        X_val, y_val = X, y_enc
        X_test, y_test = X, y_enc
    else:
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y_enc, test_size=0.15, random_state=42, stratify=y_enc
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
        )

    # Class weights for imbalanced data
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

    train_ds = SignDataset(X_train, y_train, augment=True)
    val_ds = SignDataset(X_val, y_val, augment=False)
    test_ds = SignDataset(X_test, y_test, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(train_ds) > BATCH_SIZE)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    model = SignLSTM(INPUT_DIM, HIDDEN_DIM, N_LAYERS, n_classes, DROPOUT).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    early_stop = EarlyStopping(patience=PATIENCE)

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        # ---- Train ----
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()

            # Gradient clipping
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP_NORM)

            optimizer.step()

            train_loss += loss.item() * batch_x.size(0)
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == batch_y).sum().item()
            train_total += batch_y.size(0)

        # ---- Validation ----
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)

                val_loss += loss.item() * batch_x.size(0)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == batch_y).sum().item()
                val_total += batch_y.size(0)

        train_acc = train_correct / train_total if train_total > 0 else 0
        val_acc = val_correct / val_total if val_total > 0 else 0
        avg_val_loss = val_loss / val_total if val_total > 0 else float('inf')

        scheduler.step(avg_val_loss)
        early_stop(avg_val_loss)

        # ---- Checkpointing ----
        model_save_path = os.path.join(model_dir, "sign_classifier.pt")
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'input_dim': INPUT_DIM,
                'hidden_dim': HIDDEN_DIM,
                'n_layers': N_LAYERS,
                'n_classes': n_classes,
                'dropout': DROPOUT,
                'classes': list(le.classes_),
            }, model_save_path)

        if (epoch + 1) % 10 == 0 or early_stop.early_stop:
            print(f"Ep {epoch+1:03d} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Val Loss: {avg_val_loss:.4f} | Best Val: {best_val_acc:.4f}")

        if early_stop.early_stop:
            print(f"⏹️ Early stopping triggered at epoch {epoch+1}")
            break

    # ---- Test ----
    model.load_state_dict(torch.load(model_save_path, map_location=DEVICE, weights_only=False)['model_state_dict'])
    model.eval()
    test_correct, test_total = 0, 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            outputs = model(batch_x)
            _, predicted = torch.max(outputs, 1)
            test_correct += (predicted == batch_y).sum().item()
            test_total += batch_y.size(0)

    test_acc = test_correct / test_total if test_total > 0 else 0
    print(f"\n✅ Best val accuracy: {best_val_acc:.4f}")
    print(f"✅ Test accuracy: {test_acc:.4f}")
    return model, list(le.classes_)


if __name__ == "__main__":
    train()
