import os
import glob
import torch
import numpy as np
from torch.utils.data import Dataset
from preprocessing.audio_loader import load_audio
from preprocessing.cleaning import normalize_signal, remove_silence
from features.mfcc import extract_mfcc

class CustomSpeechDataset(Dataset):
    def __init__(self, data_dir, char_map, sample_rate=16000, n_mfcc=13, n_filt=26, n_fft=512):
        """
        Args:
            data_dir (str): Path to dataset where folders are labels (e.g., data/cat/1.wav).
            char_map (dict): Map from character to integer.
        """
        self.data = []
        self.char_map = char_map
        self.sample_rate = sample_rate
        self.config = {
            'num_ceps': n_mfcc,
            'nfilt': n_filt,
            'NFFT': n_fft
        }
        
        # Walk through directory
        if not os.path.exists(data_dir):
            print(f"Warning: Directory {data_dir} does not exist.")
            return

        for label_name in os.listdir(data_dir):
            label_dir = os.path.join(data_dir, label_name)
            if not os.path.isdir(label_dir):
                continue
                
            # Files in label_dir
            for wav_file in glob.glob(os.path.join(label_dir, "*.wav")):
                self.data.append({
                    'path': wav_file,
                    'text': label_name
                })
        
        print(f"Loaded {len(self.data)} samples from {data_dir}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        fp = item['path']
        text = item['text']
        
        # Load
        sr, signal = load_audio(fp)
        if signal is None:
            # Handle error (return zeros or specific logic)
            # For simplicity, return a 1-second silence
            signal = np.zeros(self.sample_rate)
            sr = self.sample_rate
            
        # Resample if needed (skipped for simplicity, assuming user records at correct SR)
        # Preprocess
        signal = normalize_signal(signal)
        # signal = remove_silence(signal) # Optional: sometimes removing partial words is bad for simple extractors
        
        # Extract Features
        mfcc = extract_mfcc(signal, self.sample_rate, **self.config)
        mfcc = torch.FloatTensor(mfcc)
        
        # Label to Indices
        label_ind = [self.char_map.get(c, 0) for c in text.lower()]
        label_ind = torch.LongTensor(label_ind)
        
        return mfcc, label_ind
