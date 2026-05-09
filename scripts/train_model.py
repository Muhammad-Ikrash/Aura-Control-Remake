import os
import sys
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader, random_split

# ==========================================
# IMPORT MODEL
# ==========================================

sys.path.append(
    os.path.join(os.path.dirname(__file__), '..')
)

from models.lstm_model import ActionLSTM

# ==========================================
# CONFIG
# ==========================================

DATA_DIR = os.path.join(
    os.path.dirname(__file__),
    '..',
    'data',
    'landmarks'
)

ACTIONS = [
    'left',
    'right',
    'accelerate',
    'brake',
    'neutral'
]

SEQUENCE_LENGTH = 15
INPUT_SIZE = 18

BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 100

HIDDEN_SIZE = 64
NUM_LAYERS = 2

# ==========================================
# REPRODUCIBILITY
# ==========================================

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# ==========================================
# DATASET
# ==========================================

class GestureDataset(Dataset):

    def __init__(self, data_dir, actions, augment=False):

        self.sequences = []
        self.labels = []

        self.augment = augment

        for label, action in enumerate(actions):

            action_path = os.path.join(data_dir, action)

            if not os.path.exists(action_path):
                continue

            for file in os.listdir(action_path):

                if not file.endswith('.npy'):
                    continue

                path = os.path.join(action_path, file)

                sequence = np.load(path)

                # Validate sequence shape
                if sequence.shape != (SEQUENCE_LENGTH, INPUT_SIZE):
                    continue

                self.sequences.append(sequence)
                self.labels.append(label)

        self.sequences = np.array(self.sequences)
        self.labels = np.array(self.labels)

    def __len__(self):
        return len(self.labels)

    def add_noise(self, sequence):

        noise = np.random.normal(
            0,
            0.01,
            sequence.shape
        )

        return sequence + noise


    def temporal_jitter(self, sequence):

        shift = np.random.randint(-2, 3)

        return np.roll(sequence, shift, axis=0)

    def augment_sequence(self, sequence):

        if random.random() < 0.5:
            sequence = self.add_noise(sequence)

        if random.random() < 0.5:
            sequence = self.temporal_jitter(sequence)

        return sequence

    def __getitem__(self, idx):

        sequence = self.sequences[idx].copy()
        label = self.labels[idx]

        if self.augment:
            sequence = self.augment_sequence(sequence)

        return (
            torch.FloatTensor(sequence),
            torch.LongTensor([label])[0]
        )

# ==========================================
# ACCURACY
# ==========================================

def calculate_accuracy(outputs, labels):

    _, predicted = torch.max(outputs, 1)

    correct = (predicted == labels).sum().item()

    return correct / labels.size(0)

# ==========================================
# TRAINING
# ==========================================

def train_model():

    full_dataset = GestureDataset(
        DATA_DIR,
        ACTIONS,
        augment=False
    )

    if len(full_dataset) == 0:
        print("No valid dataset found.")
        return

    total_size = len(full_dataset)

    train_size = int(0.7 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size]
    )

    # Enable augmentation ONLY for train set
    train_dataset.dataset.augment = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    model = ActionLSTM(
        INPUT_SIZE,
        HIDDEN_SIZE,
        NUM_LAYERS,
        len(ACTIONS)
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0

    models_dir = os.path.join(
        os.path.dirname(__file__),
        '..',
        'models',
        'trained'
    )

    os.makedirs(models_dir, exist_ok=True)

    best_model_path = os.path.join(
        models_dir,
        'best_model.pth'
    )

    print(f"\nTraining on {device}")
    print(f"Dataset Size: {len(full_dataset)}")

    for epoch in range(NUM_EPOCHS):

        # ======================
        # TRAIN
        # ======================

        model.train()

        train_loss = 0
        train_acc = 0

        for x_batch, y_batch in train_loader:

            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            outputs = model(x_batch)

            loss = criterion(outputs, y_batch)

            loss.backward()

            # Gradient clipping stabilizes LSTM
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            train_loss += loss.item()
            train_acc += calculate_accuracy(
                outputs,
                y_batch
            )

        train_loss /= len(train_loader)
        train_acc /= len(train_loader)

        # ======================
        # VALIDATION
        # ======================

        model.eval()

        val_loss = 0
        val_acc = 0

        with torch.no_grad():

            for x_batch, y_batch in val_loader:

                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)

                outputs = model(x_batch)

                loss = criterion(outputs, y_batch)

                val_loss += loss.item()

                val_acc += calculate_accuracy(
                    outputs,
                    y_batch
                )

        val_loss /= len(val_loader)
        val_acc /= len(val_loader)

        print(
            f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Train Acc: {train_acc:.4f} "
            f"| Val Loss: {val_loss:.4f} "
            f"| Val Acc: {val_acc:.4f}"
        )

        # ======================
        # SAVE BEST MODEL
        # ======================

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                best_model_path
            )

            patience_counter = 0

            print(f"Saved Best Model")

        else:

            patience_counter += 1

        # ======================
        # EARLY STOPPING
        # ======================

        if patience_counter >= patience:

            print("\nEarly stopping triggered.")
            break

    print("\nTraining Complete.")

# ==========================================

if __name__ == '__main__':
    train_model()