
import os
import sys
import torch
import numpy as np

# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, 'src'))

from preprocessing.audio_loader import load_audio
from preprocessing.cleaning import normalize_signal
from features.mfcc import extract_mfcc
from model.net import SpeechRecognitionModel
from model.decoder import greedy_decoder, int_to_text

# Configuration (Must match training)
SAMPLE_RATE = 16000
N_MFCC = 13
N_FILT = 26
NFFT = 512
HIDDEN_DIM = 128
N_LAYERS = 2
CHARS = "abcdefghijklmnopqrstuvwxyzáéíóúñ "
CHAR_MAP = {c: i+1 for i, c in enumerate(CHARS)}
INT_MAP = {i+1: c for i, c in enumerate(CHARS)}
INT_MAP[0] = ""

def predict(audio_path, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Model
    model = SpeechRecognitionModel(
        n_cnn_layers=0, n_rnn_layers=N_LAYERS, rnn_dim=HIDDEN_DIM,
        n_class=len(CHARS) + 1, n_feats=N_MFCC
    ).to(device)
    
    if not os.path.exists(model_path):
        print(f"Error: Model file {model_path} not found.")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # 2. Process Audio
    sr, signal = load_audio(audio_path)
    if signal is None:
        return
        
    signal = normalize_signal(signal)
    
    # Extract Features
    mfcc = extract_mfcc(signal, SAMPLE_RATE, num_ceps=N_MFCC, nfilt=N_FILT, NFFT=NFFT)
    mfcc = torch.FloatTensor(mfcc).unsqueeze(0).to(device) # (1, Time, Feats)
    
    # 3. Predict
    with torch.no_grad():
        output = model(mfcc) # (1, Time, Class)
        decoded = greedy_decoder(output)
        
        result_text = int_to_text(decoded[0], INT_MAP)
        print(f"File: {audio_path}")
        print(f"Prediction: {result_text}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference.py <path_to_wav>")
    else:
        model_path = os.path.join(current_dir, 'data', 'best_model.pth')
        # We assume best_model exists if training ran
        predict(sys.argv[1], model_path)
