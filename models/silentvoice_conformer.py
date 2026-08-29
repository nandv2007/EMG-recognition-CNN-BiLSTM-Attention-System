# ============================================================
# File: silentvoice_conformer.py
# Purpose: Train Baseline & Proposed Model on Real Data
# ============================================================
import os
import math
import json
import random
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

warnings.filterwarnings('ignore')

# --- Configuration ---
CONFIG = {
    'processed_dir'  : './data/processed',
    'save_dir'       : './results',
    'num_classes'    : 20,
    'num_channels'   : 8,
    'batch_size'     : 32,
    'num_epochs'     : 80,
    'learning_rate'  : 1e-3,
    'weight_decay'   : 1e-4,
    'd_model'        : 128,
    'num_heads'      : 4,
    'num_layers'     : 4,
    'dropout'        : 0.15,
    'random_seed'    : 42,
}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Using Device: {DEVICE}")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

set_seed(CONFIG['random_seed'])
os.makedirs(CONFIG['save_dir'], exist_ok=True)

# ============================================================
# 1. DATASET (Loads Pre-processed Data)
# ============================================================
class ProcessedEMGDataset(Dataset):
    def __init__(self, config):
        self.data_path = os.path.join(config['processed_dir'], 'emg_dataset.pt')
        self.label_path = os.path.join(config['processed_dir'], 'label_map.json')
        
        if not os.path.exists(self.data_path):
            raise FileNotFoundError("Processed data not found! Run prepare_data.py first.")
            
        self.samples = torch.load(self.data_path)
        with open(self.label_path, 'r') as f:
            self.label_map = json.load(f)
            
        # Create word-to-index mapping
        self.word2idx = {v: int(k) for k, v in self.label_map.items()}
        self.idx2word = {int(k): v for k, v in self.label_map.items()}
        
        # Convert words to indices
        self.indices = [self.word2idx[s['word']] for s in self.samples]
        
        print(f"📦 Dataset Loaded: {len(self.samples)} samples, {len(self.label_map)} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]['data']  # Already processed (200, 8)
        y = self.indices[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

    def get_class_names(self):
        return [self.idx2word[i] for i in range(len(self.idx2word))]

# ============================================================
# 2. MODELS (Baseline & Conformer)
# ============================================================
class Baseline_CNNLSTM(nn.Module):
    def __init__(self, num_classes=20, num_channels=8):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(num_channels, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU()
        )
        self.lstm = nn.LSTM(128, 128, 2, batch_first=True, bidirectional=True, dropout=0.3)
        self.attention = nn.Linear(256, 1)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.cnn(x).transpose(1, 2)
        x, _ = self.lstm(x)
        scores = self.attention(x).squeeze(-1)
        weights = F.softmax(scores, dim=1)
        context = (weights.unsqueeze(-1) * x).sum(dim=1)
        return self.fc(context)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])

class ConformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, kernel_size=15, dropout=0.1):
        super().__init__()
        self.ff1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model*4), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model*4, d_model), nn.Dropout(dropout))
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.conv = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Conv1d(d_model, d_model*2, 1), nn.GLU(dim=1),
            nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size//2, groups=d_model),
            nn.BatchNorm1d(d_model), nn.SiLU(),
            nn.Conv1d(d_model, d_model, 1)
        )
        self.ff2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model*4), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model*4, d_model), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        res = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x)
        x = res + x
        res = x
        x = self.conv(x.transpose(1,2)).transpose(1,2)
        x = res + x
        x = x + 0.5 * self.ff2(x)
        return self.norm2(x)

class EMG_Conformer(nn.Module):
    def __init__(self, num_classes=20, in_channels=8, d_model=128, num_heads=4, num_layers=4):
        super().__init__()
        self.frontend = nn.Sequential(
            nn.Conv1d(in_channels, 64, 5, padding=2), nn.BatchNorm1d(64), nn.SiLU(),
            nn.Conv1d(64, 128, 3, stride=2, padding=1), nn.BatchNorm1d(128), nn.SiLU(),
            nn.Conv1d(128, d_model, 3, stride=2, padding=1), nn.BatchNorm1d(d_model), nn.SiLU()
        )
        self.pos_enc = PositionalEncoding(d_model)
        self.blocks = nn.ModuleList([ConformerBlock(d_model, num_heads) for _ in range(num_layers)])
        self.fc = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.3), nn.Linear(d_model, num_classes))

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.frontend(x).transpose(1, 2)
        x = self.pos_enc(x)
        for block in self.blocks:
            x = block(x)
        return self.fc(x.mean(dim=1))

# ============================================================
# 3. TRAINING & EVALUATION
# ============================================================
def train_epoch(model, loader, opt, crit, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        opt.zero_grad()
        out = model(X)
        loss = crit(out, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item() * X.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += X.size(0)
    return total_loss/total, correct/total

def evaluate(model, loader, crit, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            loss = crit(out, y)
            total_loss += loss.item() * X.size(0)
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += X.size(0)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    return total_loss/total, correct/total, np.array(all_preds), np.array(all_labels)

def run_training(model_class, name, train_loader, val_loader, test_loader, class_names):
    print(f"\n🚀 Training {name}...")
    model = model_class().to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CONFIG['num_epochs'])
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    best_acc, best_epoch = 0, 0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(1, CONFIG['num_epochs']+1):
        tr_loss, _ = train_epoch(model, train_loader, opt, crit, DEVICE)
        va_loss, va_acc, _, _ = evaluate(model, val_loader, crit, DEVICE)
        sched.step()
        
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(va_loss)
        history['val_acc'].append(va_acc*100)
        
        if va_acc > best_acc:
            best_acc, best_epoch = va_acc, epoch
            torch.save(model.state_dict(), os.path.join(CONFIG['save_dir'], f'best_{name}.pth'))
            
        if epoch % 10 == 0:
            print(f"  Ep {epoch}: Val Acc {va_acc*100:.2f}% (Best {best_acc*100:.2f}% @ {best_epoch})")
            
    # Load best and test
    model.load_state_dict(torch.load(os.path.join(CONFIG['save_dir'], f'best_{name}.pth'), map_location=DEVICE))
    _, test_acc, preds, labels = evaluate(model, test_loader, crit, DEVICE)
    f1 = f1_score(labels, preds, average='macro') * 100
    
    print(f"  ✅ {name} Final Test Acc: {test_acc*100:.2f}% | F1: {f1:.2f}%")
    return history, test_acc*100, f1, preds, labels

def plot_results(baseline_hist, proposed_hist, results_dict):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(baseline_hist['val_acc'])+1)
    
    ax[0].plot(epochs, baseline_hist['val_acc'], 'b--', label='Baseline Val')
    ax[0].plot(epochs, proposed_hist['val_acc'], 'r-', label='Conformer Val')
    ax[0].set_title('Validation Accuracy Comparison')
    ax[0].legend(); ax[0].grid(alpha=0.3)
    
    models = list(results_dict.keys())
    accs = [results_dict[m] for m in models]
    ax[1].bar(models, accs, color=['#1f77b4', '#2ca02c'])
    ax[1].set_title('Final Test Accuracy')
    ax[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG['save_dir'], 'results_summary.png'), dpi=300)
    print("  📊 Saved results_summary.png")

# ============================================================
# 4. MAIN EXECUTION
# ============================================================
def main():
    # Load Data
    dataset = ProcessedEMGDataset(CONFIG)
    n = len(dataset)
    train_ds, val_ds, test_ds = random_split(dataset, [int(0.8*n), int(0.1*n), int(0.1*n)], generator=torch.Generator().manual_seed(CONFIG['random_seed']))
    
    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG['batch_size'])
    test_loader = DataLoader(test_ds, batch_size=CONFIG['batch_size'])
    
    # Train Models
    b_hist, b_acc, b_f1, _, _ = run_training(Baseline_CNNLSTM, 'Baseline', train_loader, val_loader, test_loader, dataset.get_class_names())
    p_hist, p_acc, p_f1, preds, labels = run_training(EMG_Conformer, 'Conformer', train_loader, val_loader, test_loader, dataset.get_class_names())
    
    # Save Results
    results = {'Baseline_CNNLSTM': b_acc, 'EMG_Conformer': p_acc}
    plot_results(b_hist, p_hist, results)
    
    # Confusion Matrix
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Conformer Confusion Matrix')
    plt.savefig(os.path.join(CONFIG['save_dir'], 'confusion_matrix.png'), dpi=300)
    
    print("\n All Done! Check ./results/ for figures.")

if __name__ == '__main__':
    main()