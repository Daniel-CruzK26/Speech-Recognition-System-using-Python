import scipy.io.wavfile as wav
import numpy as np

def load_audio(file_path):
    """
    Load a WAV file.
    
    Args:
        file_path (str): Path to the WAV file.
        
    Returns:
        tuple: (sample_rate, signal) where signal is a numpy array.
    """
    try:
        sample_rate, signal = wav.read(file_path)
        # Convert to float32 if not already
        if signal.dtype == np.int16:
            signal = signal.astype(np.float32) / 32768.0
        elif signal.dtype == np.uint8:
            signal = (signal.astype(np.float32) - 128) / 128.0
            
        return sample_rate, signal
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None
