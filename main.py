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

# --- Configuration ---
SAMPLE_RATE = 16000
N_MFCC = 13
N_FILT = 26
NFFT = 512
EPOCHS = 5
BATCH_SIZE = 4 # Small batch size for demo
LEARNING_RATE = 1e-3
HIDDEN_DIM = 128
N_LAYERS = 2
DROPOUT = 0.1

# Character Map
CHARS = "abcdefghijklmnopqrstuvwxyz "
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
        # MFCC shape: (Time, Feats)? 
        # extract_mfcc returns (NumFrames, NumCeps) based on normal convention?
        # Let's check mfcc.py implementation provided previously.
        # It uses scipy.fftpack.dct with axis=1.
        # fbank shape is (nfilt, frames). wait. 
        # In mfcc.py:
        # fbank = np.zeros((nfilt, int(np.floor(NFFT / 2 + 1)))) -> This is just the filter bank matrix, shape (26, 257)
        # filter_banks = np.dot(pow_frames, fbank.T) -> pow_frames is (Frames, 257). fbank.T is (257, 26). Result (Frames, 26).
        # mfcc = dct(..., axis=1) -> (Frames, 13)
        # So shape is (Time, Feats).
        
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
    
    # Pad sequences
    spectrograms = pad_sequence(spectrograms, batch_first=True).transpose(1, 2) 
    # Valid input for most CNNs/RNNs often expect (Batch, Channel/Feat, Time) or (Batch, Time, Feat)
    # Our net expects (Batch, Time, Feats).
    # pad_sequence returns (Batch, Time, Feats).
    # Wait, lets check net.py.
    # forward(self, x): x = self.layer_norm(x). layer_norm(n_feats).
    # So net expects (Batch, Time, Feats).
    
    # My collate: pad_sequence default matches.
    # But wait, looking at my code above: transpose(1, 2) makes it (Batch, Feats, Time).
    # DELETE transpose if net expects (Batch, Time, Feats).
    # Let's correct this.
    
    spectrograms = pad_sequence(spectrograms, batch_first=True) # (Batch, Time, Feats)
    
    labels = torch.cat(labels) # CTC Loss expects concatenated labels 
    
    return spectrograms, labels, input_lengths, label_lengths

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset
    train_dataset = DummySpeechDataset(size=50)
    test_dataset = DummySpeechDataset(size=10)
    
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
    for epoch in range(1, EPOCHS + 1):
        train(model, device, train_loader, criterion, optimizer, epoch)
        
    # Test
    print("Testing...")
    test(model, device, test_loader, criterion, decoder=lambda x: greedy_decoder(x, blank_label=0))
    
    print("\nSanity Check Prediction:")
    # Pick one sample
    model.eval()
    with torch.no_grad():
        inputs, targets, input_lens, target_lens = next(iter(test_loader))
        inputs = inputs.to(device)
        output = model(inputs)
        decoded = greedy_decoder(output)
        
        print(f"Target len needed for comparison logic but simplified here.")
        print(f"First Prediction Indices: {decoded[0]}")
        print(f"As Text: '{int_to_text(decoded[0], INT_MAP)}'")
        
if __name__ == "__main__":
    main()
