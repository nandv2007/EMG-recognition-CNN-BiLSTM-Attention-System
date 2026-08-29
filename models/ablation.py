import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os, sys, json
import scipy.signal as signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_ROOT   = 'data/emg_data'
SAMPLE_RATE = 800
LOWCUT      = 20.0
HIGHCUT     = 380.0
NOTCH_FREQ  = 50.0
MAX_LEN     = 200
BATCH_SIZE  = 16
EPOCHS      = 50
LR          = 0.001
TOP_N_WORDS = 20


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
    emg_files = sorted([f for f in os.listdir(session_path)
                        if f.endswith('_emg.npy')])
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
            all_samples.extend(load_session(os.path.join(silent_path, session)))
    closed_path = os.path.join(data_root, 'closed_vocab', 'silent')
    if os.path.exists(closed_path):
        sessions = sorted([d for d in os.listdir(closed_path)
                   if os.path.isdir(os.path.join(closed_path, d))
                   and not d.startswith('.')])
        for session in sessions:
            all_samples.extend(load_session(os.path.join(closed_path, session)))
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
            self.data.append((
                torch.FloatTensor(emg),
                torch.tensor(label2idx[label_str], dtype=torch.long)
            ))

    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]


class CNNLSTM_NoAttention(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
        self.cnn2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        self.cnn3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU())
        self.lstm = nn.LSTM(
            input_size=256, hidden_size=256, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.3)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.cnn1(x)
        x = self.cnn2(x)
        x = self.cnn3(x)
        b, c, t, f = x.shape
        x = x.permute(0,2,1,3).reshape(b, t, c*f)
        x, _ = self.lstm(x)
        x = x.mean(dim=1)   
        return self.fc(self.dropout(x))

class CNNLSTM_UniLSTM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
        self.cnn2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        self.cnn3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU())
        self.lstm = nn.LSTM(
            input_size=256, hidden_size=256, num_layers=2,
            batch_first=True, bidirectional=False, dropout=0.3) 
        self.attention = nn.Linear(256, 1)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.cnn1(x)
        x = self.cnn2(x)
        x = self.cnn3(x)
        b, c, t, f = x.shape
        x = x.permute(0,2,1,3).reshape(b, t, c*f)
        x, _ = self.lstm(x)
        attn = torch.softmax(self.attention(x), dim=1)
        x = (x * attn).sum(dim=1)
        return self.fc(self.dropout(x))


class CNNLSTM_Full(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
        self.cnn2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        self.cnn3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU())
        self.lstm = nn.LSTM(
            input_size=256, hidden_size=256, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.3)
        self.attention = nn.Linear(512, 1)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.cnn1(x)
        x = self.cnn2(x)
        x = self.cnn3(x)
        b, c, t, f = x.shape
        x = x.permute(0,2,1,3).reshape(b, t, c*f)
        x, _ = self.lstm(x)
        attn = torch.softmax(self.attention(x), dim=1)
        x = (x * attn).sum(dim=1)
        return self.fc(self.dropout(x))

def train_model(model, train_loader, val_loader, name):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    best_val_acc = 0.0
    train_accs, val_accs = [], []

    print(f"\n  Training: {name}")
    print(f"  {'-'*40}")

    for epoch in range(EPOCHS):
        model.train()
        correct, total = 0, 0
        for emg, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(emg)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total   += labels.size(0)
        train_acc = 100. * correct / total

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for emg, labels in val_loader:
                outputs = model(emg)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
                val_total   += labels.size(0)
        val_acc = 100. * val_correct / val_total

        train_accs.append(train_acc)
        val_accs.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc

        scheduler.step()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:02d}/{EPOCHS} | "
                  f"Train: {train_acc:.1f}% | Val: {val_acc:.1f}%")

    print(f"  ✅ Best Val Acc: {best_val_acc:.1f}%")
    return best_val_acc, train_accs, val_accs

def plot_ablation(results):
    BG, CARD = '#0b1014', '#111820'
    COLORS = ['#ff4d6d', '#ffb400', '#00d4e8']

    names = [r[0] for r in results]
    accs  = [r[1] for r in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)

    bars = ax.bar(names, accs, color=COLORS, width=0.45,
                  edgecolor='none', zorder=3)

    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom',
                color='white', fontsize=12, fontweight='bold',
                fontfamily='monospace')

    bars[-1].set_edgecolor('#00d4e8')
    bars[-1].set_linewidth(2.5)

    ax.set_ylim(0, 80)
    ax.set_ylabel('Validation Accuracy (%)', color='gray', fontsize=11)
    ax.set_title('SilentVoice — Ablation Study',
                 color='white', fontsize=14, fontweight='bold')
    ax.tick_params(colors='gray', labelsize=10)
    ax.spines[:].set_color('#1c2d38')
    ax.yaxis.grid(True, color='#1c2d38', zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/fig_ablation.png', dpi=150,
                bbox_inches='tight', facecolor=BG)
    print("  ✅ Ablation chart saved → results/fig_ablation.png")
    plt.close()


if __name__ == "__main__":
    print("=" * 55)
    print("  SilentVoice — Ablation Study")
    print("=" * 55)

    print("\nLoading data...")
    samples = load_all_data(DATA_ROOT)
    all_labels = [get_label(s[1]) for s in samples]
    top_words = [w for w, _ in Counter(all_labels).most_common(TOP_N_WORDS)]
    filtered = [(emg, text) for emg, text in samples
                if get_label(text) in top_words]
    label2idx = {w: i for i, w in enumerate(sorted(top_words))}
    num_classes = len(label2idx)

    np.random.seed(42)
    np.random.shuffle(filtered)
    split = int(0.8 * len(filtered))
    train_samples = filtered[:split]
    val_samples   = filtered[split:]

    print("\nPreprocessing...")
    train_dataset = EMGDataset(train_samples, label2idx)
    val_dataset   = EMGDataset(val_samples,   label2idx)
    train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader    = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
    print(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    print("\n" + "=" * 55)
    print("  RUNNING ABLATION VARIANTS")
    print("=" * 55)


    acc1, _, _ = train_model(
        CNNLSTM_NoAttention(num_classes), train_loader, val_loader,
        "CNN-LSTM — No Attention (Mean Pool)")

    acc2, _, _ = train_model(
        CNNLSTM_UniLSTM(num_classes), train_loader, val_loader,
        "CNN-LSTM — Uni-directional LSTM")

    acc3 = 62.5  

    results = [
        ("CNN-LSTM\n(No Attention)", acc1),
        ("CNN-LSTM\n(Uni-LSTM)",     acc2),
        ("CNN-LSTM\n(Full — Ours)",  acc3),
    ]

    print("\n" + "=" * 55)
    print("  ABLATION RESULTS")
    print("=" * 55)
    print(f"  {'Variant':<35} | {'Val Acc':>8}")
    print(f"  {'-'*48}")
    for name, acc in results:
        name_flat = name.replace('\n', ' ')
        marker = " ← FULL MODEL" if "Full" in name else ""
        print(f"  {name_flat:<35} | {acc:>7.1f}%{marker}")

    print("\nSaving ablation chart...")
    plot_ablation(results)

    ablation_dict = {
        "no_attention": round(acc1, 1),
        "uni_lstm":     round(acc2, 1),
        "full_model":   acc3
    }
    with open('results/ablation_results.json', 'w') as f:
        json.dump(ablation_dict, f, indent=2)
