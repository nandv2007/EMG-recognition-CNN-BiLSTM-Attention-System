import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import sys
import json
import scipy.signal as signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.cnn_lstm import SilentVoiceCNN_LSTM

DATA_ROOT    = 'data/emg_data'
SAMPLE_RATE  = 800
LOWCUT       = 20.0
HIGHCUT      = 380.0
NOTCH_FREQ   = 50.0
MAX_LEN      = 200
BATCH_SIZE   = 16
EPOCHS       = 50
LR           = 0.001
TOP_N_WORDS  = 20   

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyq = fs / 2
    b, a = signal.butter(order, [lowcut/nyq, highcut/nyq], btype='band')
    return signal.filtfilt(b, a, data, axis=0)

def notch_filter(data, freq, fs, Q=30):
    b, a = signal.iirnotch(freq / (fs / 2), Q)
    return signal.filtfilt(b, a, data, axis=0)

def normalize(data):
    mean = data.mean(axis=0, keepdims=True)
    std  = data.std(axis=0, keepdims=True) + 1e-8
    return (data - mean) / std

def preprocess_emg(emg):
    emg = bandpass_filter(emg, LOWCUT, HIGHCUT, SAMPLE_RATE)
    emg = notch_filter(emg, NOTCH_FREQ, SAMPLE_RATE)
    emg = normalize(emg)
    return emg

def pad_or_trim(emg, max_len=MAX_LEN):
    if emg.shape[0] > max_len:
        return emg[:max_len, :]
    pad = np.zeros((max_len - emg.shape[0], emg.shape[1]))
    return np.vstack([emg, pad])

def get_label(text):
    return text.strip().split()[0].lower().strip('.,!?";:')

def load_session(session_path):
    samples = []
    all_files = os.listdir(session_path)
    emg_files = sorted([f for f in all_files if f.endswith('_emg.npy')])
    for emg_file in emg_files:
        idx = emg_file.split('_')[0]
        emg = np.load(os.path.join(session_path, emg_file))
        info_path = os.path.join(session_path, f'{idx}_info.json')
        if not os.path.exists(info_path):
            continue
        with open(info_path) as f:
            info = json.load(f)
        text = info.get('text', '')
        if text:
            samples.append((emg, text))
    return samples

def load_all_data(data_root):
    all_samples = []
    silent_path = os.path.join(data_root, 'silent_parallel_data')
    if os.path.exists(silent_path):
        sessions = sorted([d for d in os.listdir(silent_path)
                   if os.path.isdir(os.path.join(silent_path, d))
                   and not d.startswith('.')])
        for session in sessions:
            samples = load_session(os.path.join(silent_path, session))
            all_samples.extend(samples)
    closed_path = os.path.join(data_root, 'closed_vocab', 'silent')
    if os.path.exists(closed_path):
        sessions = sorted([d for d in os.listdir(closed_path)
                   if os.path.isdir(os.path.join(closed_path, d))
                   and not d.startswith('.')])
        for session in sessions:
            samples = load_session(os.path.join(closed_path, session))
            all_samples.extend(samples)
    return all_samples

class EMGDataset(Dataset):
    def __init__(self, samples, label2idx):
        self.data = []
        for emg, text in samples:
            label_str = get_label(text)
            if label_str not in label2idx:
                continue
            emg = preprocess_emg(emg)
            emg = pad_or_trim(emg)
            label = label2idx[label_str]
            self.data.append((
                torch.FloatTensor(emg),
                torch.tensor(label, dtype=torch.long)
            ))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def plot_results(train_losses, val_losses, train_accs, val_accs):
    os.makedirs('results', exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#0b1014')

    ax1.plot(train_losses, color='#00d4e8', linewidth=2, label='Train Loss')
    ax1.plot(val_losses,   color='#ff4d6d', linewidth=2, label='Val Loss')
    ax1.set_title('Loss', color='white', fontsize=13)
    ax1.set_xlabel('Epoch', color='gray')
    ax1.set_ylabel('Loss',  color='gray')
    ax1.legend(facecolor='#111820', labelcolor='white')
    ax1.set_facecolor('#111820')
    ax1.tick_params(colors='gray')

    ax2.plot(train_accs, color='#a8ff3e', linewidth=2, label='Train Acc')
    ax2.plot(val_accs,   color='#ffb400', linewidth=2, label='Val Acc')
    ax2.set_title('Accuracy', color='white', fontsize=13)
    ax2.set_xlabel('Epoch', color='gray')
    ax2.set_ylabel('Accuracy %', color='gray')
    ax2.legend(facecolor='#111820', labelcolor='white')
    ax2.set_facecolor('#111820')
    ax2.tick_params(colors='gray')

    plt.tight_layout()
    plt.savefig('results/training_results.png', dpi=150,
                bbox_inches='tight', facecolor='#0b1014')
    print("   Graph saved → results/training_results.png")

def train():
    print("=" * 50)
    print("  SilentVoice — Training CNN-LSTM")
    print("=" * 50)

    # Load data
    print("\n Loading data...")
    samples = load_all_data(DATA_ROOT)
    print(f"   {len(samples)} total samples loaded")

    # Find top N most common first words
    all_labels = [get_label(s[1]) for s in samples]
    counter = Counter(all_labels)
    top_words = [w for w, _ in counter.most_common(TOP_N_WORDS)]
    print(f"\n   Top {TOP_N_WORDS} words: {top_words}")

    # Filter samples to only top words
    filtered = [(emg, text) for emg, text in samples
                if get_label(text) in top_words]
    print(f"   Filtered to {len(filtered)} samples")

    # Build label map
    label2idx = {w: i for i, w in enumerate(sorted(top_words))}
    num_classes = len(label2idx)
    print(f"   {num_classes} classes")

    # Split 80/20
    np.random.seed(42)
    np.random.shuffle(filtered)
    split = int(0.8 * len(filtered))
    train_samples = filtered[:split]
    val_samples   = filtered[split:]
    print(f"   Train: {len(train_samples)} | Val: {len(val_samples)}")

    # Create datasets
    print("\n Preprocessing (takes 1-2 mins)...")
    train_dataset = EMGDataset(train_samples, label2idx)
    val_dataset   = EMGDataset(val_samples,   label2idx)
    print(f"   Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)

    # Model
    model     = SilentVoiceCNN_LSTM(num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    best_val_acc = 0.0

    print(f"\n🔄 Training for {EPOCHS} epochs...")
    print("-" * 50)

    for epoch in range(EPOCHS):
        # Training
        model.train()
        total_loss, correct, total = 0, 0, 0
        for emg, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(emg)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total   += labels.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc  = 100. * correct / total

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for emg, labels in val_loader:
                outputs  = model(emg)
                loss     = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
                val_total   += labels.size(0)

        val_loss = val_loss / len(val_loader)
        val_acc  = 100. * val_correct / val_total

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs('results', exist_ok=True)
            torch.save(model.state_dict(), 'results/best_model.pt')

        scheduler.step()

        print(f"  Epoch {epoch+1:02d}/{EPOCHS} | "
              f"Loss: {train_loss:.3f} | "
              f"Train: {train_acc:.1f}% | "
              f"Val: {val_acc:.1f}%")

    print("-" * 50)
    print(f"\n Training Complete!")
    print(f"    Best Val Accuracy : {best_val_acc:.1f}%")
    print(f"    Model saved       → results/best_model.pt")

    print("\n Saving graphs...")
    plot_results(train_losses, val_losses, train_accs, val_accs)

    with open('results/label2idx.json', 'w') as f:
        json.dump(label2idx, f)
    print("   Labels saved → results/label2idx.json")

    print(f"\n Final Results:")
    print(f"   Train Accuracy : {train_accs[-1]:.1f}%")
    print(f"   Val Accuracy   : {val_accs[-1]:.1f}%")
    print(f"   Best Val Acc   : {best_val_acc:.1f}%")

if __name__ == "__main__":
    train()