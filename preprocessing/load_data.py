import numpy as np
import json
import os
import scipy.signal as signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA_ROOT   = 'data/emg_data'
SAMPLE_RATE = 800
LOWCUT      = 20.0
HIGHCUT     = 380.0
NOTCH_FREQ  = 50.0

def load_session(session_path):
    samples = []
    all_files = os.listdir(session_path)
    emg_files = sorted([f for f in all_files if f.endswith('_emg.npy')])
    print(f"  Found {len(emg_files)} EMG files in {os.path.basename(session_path)}")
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

def load_all_data(data_root):
    all_samples = []
    silent_path = os.path.join(data_root, 'silent_parallel_data')
    if os.path.exists(silent_path):
        sessions = sorted([d for d in os.listdir(silent_path)
                   if os.path.isdir(os.path.join(silent_path, d))
                   and not d.startswith('.')])
        print(f"\n📂 Found {len(sessions)} silent sessions:")
        for session in sessions:
            samples = load_session(os.path.join(silent_path, session))
            all_samples.extend(samples)
            print(f"  ✅ {session}: {len(samples)} samples")
    closed_path = os.path.join(data_root, 'closed_vocab', 'silent')
    if os.path.exists(closed_path):
        sessions = sorted([d for d in os.listdir(closed_path)
                   if os.path.isdir(os.path.join(closed_path, d))
                   and not d.startswith('.')])
        print(f"\n📂 Found {len(sessions)} closed vocab sessions:")
        for session in sessions:
            samples = load_session(os.path.join(closed_path, session))
            all_samples.extend(samples)
            print(f"  ✅ {session}: {len(samples)} samples")
    return all_samples

def visualize_sample(emg, text):
    os.makedirs('results', exist_ok=True)
    colors = ['#00d4e8','#a8ff3e','#ff4d6d','#a78bfa',
              '#ffb400','#f472b6','#00e5ff','#ff6b35']
    names  = ['Ch-1','Ch-2','Ch-3','Ch-4','Ch-5','Ch-6','Ch-7','Ch-8']
    fig, axes = plt.subplots(8, 1, figsize=(14, 10))
    fig.patch.set_facecolor('#0b1014')
    fig.suptitle(f'SilentVoice EMG\n"{text}"',
                 color='white', fontsize=11)
    t = np.arange(emg.shape[0]) / SAMPLE_RATE
    for i, ax in enumerate(axes):
        ax.plot(t, emg[:, i], color=colors[i], linewidth=0.8)
        ax.set_ylabel(names[i], color=colors[i], fontsize=7,
                      rotation=0, labelpad=40)
        ax.set_facecolor('#111820')
        ax.tick_params(colors='gray', labelsize=7)
        if i < 7:
            ax.set_xticks([])
    axes[-1].set_xlabel('Time (s)', color='gray', fontsize=9)
    plt.tight_layout()
    plt.savefig('results/emg_preview.png', dpi=150,
                bbox_inches='tight', facecolor='#0b1014')
    print("  ✅ Graph saved → results/emg_preview.png")

if __name__ == "__main__":
    print("=" * 50)
    print("  SilentVoice — Data Loader")
    print("=" * 50)
    print("\n🔄 Loading dataset...")
    samples = load_all_data(DATA_ROOT)
    print(f"\n✅ Total samples loaded: {len(samples)}")
    if len(samples) == 0:
        print("❌ No samples found.")
    else:
        emg, text = samples[0]
        print(f"\n📊 First Sample:")
        print(f"   Text  : {text}")
        print(f"   Shape : {emg.shape}")
        print(f"   Range : {emg.min():.2f} to {emg.max():.2f}")
        print("\n🔄 Preprocessing...")
        emg_clean = preprocess_emg(emg)
        print(f"   ✅ Shape     : {emg_clean.shape}")
        print(f"   ✅ Range     : {emg_clean.min():.2f} to {emg_clean.max():.2f}")
        print("\n🔄 Saving graph...")
        visualize_sample(emg_clean, text)
        print(f"\n All done! {len(samples)} samples ready for training!")