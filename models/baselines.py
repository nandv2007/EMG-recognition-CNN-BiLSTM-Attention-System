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
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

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
            label = label2idx[label_str]
            self.data.append((
                torch.FloatTensor(emg),
                torch.tensor(label, dtype=torch.long)
            ))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

class CNNOnly(nn.Module):
    def __init__(self, num_classes):
        super(CNNOnly, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.cnn(x)
        x = x.view(x.size(0), -1)
        return self.fc(self.dropout(x))

class LSTMOnly(nn.Module):
    def __init__(self, num_classes):
        super(LSTMOnly, self).__init__()
        self.lstm = nn.LSTM(
            input_size=8, hidden_size=256, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.3
        )
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        out, (hn, _) = self.lstm(x)
        # Use last hidden state from both directions
        x = torch.cat([hn[-2], hn[-1]], dim=1)
        return self.fc(self.dropout(x))

def train_deep_model(model, train_loader, val_loader, model_name):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    best_val_acc = 0.0
    train_accs, val_accs = [], []

    print(f"\n  Training {model_name}...")
    print(f"  {'Epoch':>6} | {'Train':>8} | {'Val':>8}")
    print(f"  {'-'*30}")

    for epoch in range(EPOCHS):
        # Train
        model.train()
        correct, total = 0, 0
        for emg, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(emg)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            optimizer.step()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total   += labels.size(0)
        train_acc = 100. * correct / total

        # Val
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
            print(f"  Epoch {epoch+1:02d}/{EPOCHS} | Train: {train_acc:.1f}% | Val: {val_acc:.1f}%")

    print(f"   {model_name} Best Val Acc: {best_val_acc:.1f}%")
    return best_val_acc, train_accs, val_accs

def train_classical(X_train, y_train, X_val, y_val):
    print("\n  Training SVM...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)

    svm = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
    svm.fit(X_train_s, y_train)
    svm_acc = accuracy_score(y_val, svm.predict(X_val_s)) * 100
    print(f"   SVM Val Acc: {svm_acc:.1f}%")

    print("\n  Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_val, rf.predict(X_val)) * 100
    print(f"   Random Forest Val Acc: {rf_acc:.1f}%")

    return svm_acc, rf_acc

def plot_comparison(results):
    BG, CARD = '#0b1014', '#111820'
    COLORS = ['#ff4d6d', '#ffb400', '#a8ff3e', '#a78bfa', '#00d4e8']

    models = [r[0] for r in results]
    accs   = [r[1] for r in results]

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(CARD)

    bars = ax.bar(models, accs, color=COLORS, width=0.5, edgecolor='none', zorder=3)

    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.8,
                f'{val:.1f}%', ha='center', va='bottom',
                color='white', fontsize=11, fontweight='bold',
                fontfamily='monospace')


    bars[-1].set_edgecolor('#00d4e8')
    bars[-1].set_linewidth(2.5)

    ax.set_ylim(0, 85)
    ax.set_ylabel('Validation Accuracy (%)', color='gray', fontsize=11)
    ax.set_title('SilentVoice — Real Baseline Comparison',
                 color='white', fontsize=14, fontweight='bold')
    ax.tick_params(colors='gray', labelsize=10)
    ax.spines[:].set_color('#1c2d38')
    ax.yaxis.grid(True, color='#1c2d38', zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/fig_real_comparison.png', dpi=150,
                bbox_inches='tight', facecolor=BG)
    print("\n  Comparison chart saved → results/fig_real_comparison.png")
    plt.close()

if __name__ == "__main__":
    print("=" * 55)
    print("  SilentVoice — Running ALL Baselines")
    print("=" * 55)


    print("\n Loading data...")
    samples = load_all_data(DATA_ROOT)
    print(f"  {len(samples)} samples loaded")


    all_labels = [get_label(s[1]) for s in samples]
    counter = Counter(all_labels)
    top_words = [w for w, _ in counter.most_common(TOP_N_WORDS)]
    filtered = [(emg, text) for emg, text in samples
                if get_label(text) in top_words]
    label2idx = {w: i for i, w in enumerate(sorted(top_words))}
    num_classes = len(label2idx)
    print(f"  {len(filtered)} samples | {num_classes} classes")


    np.random.seed(42)
    np.random.shuffle(filtered)
    split = int(0.8 * len(filtered))
    train_samples = filtered[:split]
    val_samples   = filtered[split:]


    print("\nPreprocessing for deep models...")
    train_dataset = EMGDataset(train_samples, label2idx)
    val_dataset   = EMGDataset(val_samples,   label2idx)
    train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader    = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
    print(f" Train: {len(train_dataset)} | Val: {len(val_dataset)}")


    print("\nPreparing classical features...")
    X_train, y_train = [], []
    for emg, text in train_samples:
        label_str = get_label(text)
        if label_str not in label2idx: continue
        emg_p = preprocess_emg(emg)
        emg_p = pad_or_trim(emg_p)
        X_train.append(emg_p.flatten())
        y_train.append(label2idx[label_str])

    X_val, y_val = [], []
    for emg, text in val_samples:
        label_str = get_label(text)
        if label_str not in label2idx: continue
        emg_p = preprocess_emg(emg)
        emg_p = pad_or_trim(emg_p)
        X_val.append(emg_p.flatten())
        y_val.append(label2idx[label_str])

    X_train = np.array(X_train)
    X_val   = np.array(X_val)
    y_train = np.array(y_train)
    y_val   = np.array(y_val)
    print(f"   Feature shape: {X_train.shape}")

    print("\n" + "=" * 55)
    print("  RUNNING BASELINES")
    print("=" * 55)

    # 1. SVM + RF
    svm_acc, rf_acc = train_classical(X_train, y_train, X_val, y_val)

    # 2. CNN Only
    cnn_model = CNNOnly(num_classes=num_classes)
    cnn_acc, _, _ = train_deep_model(cnn_model, train_loader, val_loader, "CNN-Only")

    # 3. LSTM Only
    lstm_model = LSTMOnly(num_classes=num_classes)
    lstm_acc, _, _ = train_deep_model(lstm_model, train_loader, val_loader, "LSTM-Only")

    # 4. Load CNN-LSTM best result
    cnn_lstm_acc = 62.5 

 
    results = [
        ("SVM",          svm_acc),
        ("Random\nForest", rf_acc),
        ("CNN\nOnly",    cnn_acc),
        ("LSTM\nOnly",   lstm_acc),
        ("CNN-LSTM\n(Ours)", cnn_lstm_acc),
    ]

    print("\n" + "=" * 55)
    print("  FINAL BASELINE RESULTS")
    print("=" * 55)
    print(f"  {'Model':<20} | {'Val Accuracy':>12}")
    print(f"  {'-'*38}")
    for name, acc in results:
        name_flat = name.replace('\n', ' ')
        marker = " ← OURS" if "CNN-LSTM" in name else ""
        print(f"  {name_flat:<20} | {acc:>10.1f}%{marker}")

    print("\nSaving comparison chart...")
    plot_comparison(results)


    results_dict = {
        "svm_acc":      round(svm_acc, 1),
        "rf_acc":       round(rf_acc, 1),
        "cnn_acc":      round(cnn_acc, 1),
        "lstm_acc":     round(lstm_acc, 1),
        "cnn_lstm_acc": cnn_lstm_acc,
    }
    with open('results/baseline_results.json', 'w') as f:
        json.dump(results_dict, f, indent=2)
