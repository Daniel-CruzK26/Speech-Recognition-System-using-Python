import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, 'src'))

from preprocessing.cleaning import normalize_signal
from features.mfcc import extract_mfcc
from model.net import SpeechRecognitionModel
from model.decoder import greedy_decoder, int_to_text
from model.trainer import train, test
from evaluation.metrics import calculate_wer
from preprocessing.dataset import CustomSpeechDataset

# --- Configuration ---
SAMPLE_RATE = 16000
N_MFCC = 13
N_FILT = 26
NFFT = 512
EPOCHS = 50 # Increased for better convergence on real data
BATCH_SIZE = 4
LEARNING_RATE = 1e-3
HIDDEN_DIM = 128
N_LAYERS = 2
DROPOUT = 0.1

# Character Map (Spanish Support)
CHARS = "abcdefghijklmnopqrstuvwxyzáéíóúñ "
CHAR_MAP = {c: i+1 for i, c in enumerate(CHARS)} # 0 is blank
INT_MAP = {i+1: c for i, c in enumerate(CHARS)}
INT_MAP[0] = "" # Blank

# --- Dummy Dataset ---
class DummySpeechDataset(Dataset):
    def __init__(self, size=20):
        self.size = size
        self.data = []
        for _ in range(size):
            # Generate random "audio": sum of sines
            duration = np.random.uniform(1.0, 3.0) # Seconds
            t = np.linspace(0, duration, int(duration * SAMPLE_RATE))
            freq = np.random.uniform(200, 800)
            signal = np.sin(2 * np.pi * freq * t) + 0.1 * np.random.randn(len(t))
            
            # Generate random "text" label of length 5-10
            label_len = np.random.randint(5, 10)
            label = "".join([CHARS[np.random.randint(0, len(CHARS))] for _ in range(label_len)])
            
            self.data.append((signal.astype(np.float32), label))

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        signal, label = self.data[idx]
        
        # Preprocessing
        signal = normalize_signal(signal)
        
        # Feature Extraction
        mfcc = extract_mfcc(signal, SAMPLE_RATE, num_ceps=N_MFCC, nfilt=N_FILT, NFFT=NFFT)
        mfcc = torch.FloatTensor(mfcc)
        
        # Label Transform
        label_ind = [CHAR_MAP.get(c, 0) for c in label]
        label_ind = torch.LongTensor(label_ind)
        
        return mfcc, label_ind

def collate_fn(batch):
    spectrograms = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    
    input_lengths = torch.LongTensor([s.size(0) for s in spectrograms])
    label_lengths = torch.LongTensor([len(l) for l in labels])

    # Pad sequences to (Batch, Time, Feats)
    spectrograms = pad_sequence(spectrograms, batch_first=True) 
    
    labels = torch.cat(labels) 
    
    return spectrograms, labels, input_lengths, label_lengths

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Dataset Loading ---
    data_path = os.path.join(current_dir, 'data', 'Audio')
    if os.path.exists(data_path) and len(os.listdir(data_path)) > 0:
        print(f"Loading real data from {data_path}...")
        full_dataset = CustomSpeechDataset(data_path, CHAR_MAP, SAMPLE_RATE)
        
        # Simple split (80/20)
        train_size = int(0.8 * len(full_dataset))
        test_size = len(full_dataset) - train_size
        train_dataset, test_dataset = torch.utils.data.random_split(full_dataset, [train_size, test_size])
    else:
        print("Real data directory 'data/Audio' not found or empty. Using DUMMY data for demo.")
        train_dataset = DummySpeechDataset(size=50)
        test_dataset = DummySpeechDataset(size=10)
    
    print(f"Train size: {len(train_dataset)}, Test size: {len(test_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    # Model
    model = SpeechRecognitionModel(
        n_cnn_layers=0, n_rnn_layers=N_LAYERS, rnn_dim=HIDDEN_DIM, 
        n_class=len(CHARS) + 1, n_feats=N_MFCC
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CTCLoss(blank=0).to(device)
    
    # Train
    best_loss = float('inf')
    save_path = os.path.join(current_dir, 'data', 'best_model.pth')
    
    for epoch in range(1, EPOCHS + 1):
        train_loss = train(model, device, train_loader, criterion, optimizer, epoch)
        test_loss = test(model, device, test_loader, criterion, decoder=lambda x: greedy_decoder(x, blank_label=0))
        
        if test_loss < best_loss:
            best_loss = test_loss
            torch.save(model.state_dict(), save_path)
            print(f"New best model saved with loss: {best_loss:.4f}")

    print("Training Complete.")
    
    # Load best model for final check
    print(f"Loading best model from {save_path}...")
    model.load_state_dict(torch.load(save_path))
    
    print("\nSanity Check Prediction (Best Model):")
    # Pick one sample
    model.eval()
    with torch.no_grad():
        if len(test_loader) > 0:
            inputs, targets, input_lens, target_lens = next(iter(test_loader))
            inputs = inputs.to(device)
            output = model(inputs) # (Batch, Time, Class)
            
            # Print Raw Indices for first item in batch
            raw_indices = torch.argmax(output, dim=2)[0]
            print(f"Raw Indices Sequence: {raw_indices.tolist()}")
            
            decoded = greedy_decoder(output)
            
            print(f"Reference: '{int_to_text(targets[:target_lens[0]].tolist(), INT_MAP)}'")
            print(f"Prediction: '{int_to_text(decoded[0], INT_MAP)}'")
        
if __name__ == "__main__":
    main()
