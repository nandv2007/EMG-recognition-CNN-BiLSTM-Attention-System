# ============================================================
# File: prepare_data.py
# Purpose: Preprocess Raw Gaddy-Klein Data for Training
# ============================================================
import os
import json
import numpy as np
import torch
from scipy.signal import butter, filtfilt, iirnotch
from collections import Counter
from tqdm import tqdm

# --- Configuration ---
RAW_DATA_DIR   = './data/raw'
PROCESSED_DIR  = './data/processed'
EMG_SUBDIR     = 'emg'
LABELS_FILE    = 'transcripts.json'  # Adjust if your file is named differently
TARGET_LEN     = 200
SAMPLE_RATE    = 800
TOP_N_WORDS    = 20

os.makedirs(PROCESSED_DIR, exist_ok=True)

# --- Preprocessing Functions (Matches Paper Section III.C) ---
def bandpass_filter(signal, lowcut=20, highcut=380, fs=800):
    nyq = 0.5 * fs
    b, a = butter(4, [lowcut/nyq, highcut/nyq], btype='band')
    return filtfilt(b, a, signal, axis=0)

def notch_filter(signal, freq=50, fs=800):
    nyq = 0.5 * fs
    b, a = iirnotch(freq/nyq, Q=30)
    return filtfilt(b, a, signal, axis=0)

def normalize_signal(signal):
    mean = signal.mean(axis=0, keepdims=True)
    std = signal.std(axis=0, keepdims=True) + 1e-8
    return (signal - mean) / std

def pad_or_truncate(signal, target_len=200):
    T = signal.shape[0]
    if T >= target_len:
        return signal[:target_len]
    else:
        pad = np.zeros((target_len - T, signal.shape[1]))
        return np.vstack([signal, pad])

def preprocess_emg(raw_emg):
    # raw_emg shape: (Time, 8)
    s = bandpass_filter(raw_emg)
    s = notch_filter(s)
    s = normalize_signal(s)
    s = pad_or_truncate(s, TARGET_LEN)
    return s.astype(np.float32)

# --- Main Preparation Logic ---
def prepare_dataset():
    print("🔍 Loading Transcripts...")
    label_path = os.path.join(RAW_DATA_DIR, LABELS_FILE)
    
    # Fallback if specific file structure differs
    if not os.path.exists(label_path):
        # Try to find any json file in raw dir
        json_files = [f for f in os.listdir(RAW_DATA_DIR) if f.endswith('.json')]
        if json_files:
            label_path = os.path.join(RAW_DATA_DIR, json_files[0])
            print(f"  Found alternative label file: {json_files[0]}")
        else:
            raise FileNotFoundError("No transcript JSON found in data/raw/")

    with open(label_path, 'r') as f:
        all_labels = json.load(f)

    print("🔢 Selecting Top 20 Words...")
    # Clean labels (lowercase, remove punctuation)
    clean_labels = {k: v.lower().strip('.,!?') for k, v in all_labels.items()}
    word_counts = Counter(clean_labels.values())
    top_words = [w for w, _ in word_counts.most_common(TOP_N_WORDS)]
    print(f"  Top 20 words: {top_words}")

    valid_samples = []
    print("📡 Processing EMG Signals...")
    
    # Iterate through all recordings
    for rec_id, word in tqdm(clean_labels.items(), desc="Processing"):
        if word not in top_words:
            continue
        
        # Construct file path (Adjust extension based on your download: .npy, .mat, .csv)
        # Common Gaddy-Klein structure: emg/{rec_id}.npy
        file_path = os.path.join(RAW_DATA_DIR, EMG_SUBDIR, f"{rec_id}.npy")
        
        # Fallback for different extensions
        if not os.path.exists(file_path):
            file_path = os.path.join(RAW_DATA_DIR, EMG_SUBDIR, f"{rec_id}.mat")
        if not os.path.exists(file_path):
            # Try finding any file starting with rec_id
            found = False
            for f in os.listdir(os.path.join(RAW_DATA_DIR, EMG_SUBDIR)):
                if f.startswith(rec_id) and (f.endswith('.npy') or f.endswith('.mat')):
                    file_path = os.path.join(RAW_DATA_DIR, EMG_SUBDIR, f)
                    found = True
                    break
            if not found:
                continue

        try:
            if file_path.endswith('.npy'):
                raw_emg = np.load(file_path)
            elif file_path.endswith('.mat'):
                import scipy.io
                raw_emg = scipy.io.loadmat(file_path)['emg'] # Adjust key if needed
            else:
                continue
            
            # Ensure shape is (Time, 8)
            if raw_emg.shape[1] != 8:
                raw_emg = raw_emg.T
            
            processed = preprocess_emg(raw_emg)
            valid_samples.append({
                'id': rec_id,
                'word': word,
                'data': processed
            })
        except Exception as e:
            print(f"  ️ Error loading {rec_id}: {e}")
            continue

    print(f"✅ Total Valid Samples: {len(valid_samples)}")
    
    # Save processed data
    print(" Saving Processed Dataset...")
    torch.save(valid_samples, os.path.join(PROCESSED_DIR, 'emg_dataset.pt'))
    
    # Save label mapping for later decoding
    label_map = {i: w for i, w in enumerate(top_words)}
    with open(os.path.join(PROCESSED_DIR, 'label_map.json'), 'w') as f:
        json.dump(label_map, f)
        
    print("🎉 Preparation Complete! Ready for training.")

if __name__ == '__main__':
    prepare_dataset()