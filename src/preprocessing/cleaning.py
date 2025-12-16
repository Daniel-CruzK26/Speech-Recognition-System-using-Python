import numpy as np

def normalize_signal(signal):
    """
    Normalize signal to have a maximum absolute value of 1.
    """
    max_val = np.max(np.abs(signal))
    if max_val > 0:
        return signal / max_val
    return signal

def remove_silence(signal, frame_len=1024, threshold=0.01):
    """
    Remove silence from the beginning and end of the signal based on energy.
    
    Args:
        signal (np.array): Input audio signal.
        frame_len (int): Length of the frame for energy calculation.
        threshold (float): Energy threshold relative to signal max energy.
        
    Returns:
        np.array: Signal with silence trimmed.
    """
    if len(signal) < frame_len:
        return signal
        
    # Calculate energy in frames
    num_frames = len(signal) // frame_len
    energies = []
    
    for i in range(num_frames):
        frame = signal[i*frame_len : (i+1)*frame_len]
        energy = np.sum(frame**2)
        energies.append(energy)
        
    energies = np.array(energies)
    max_energy = np.max(energies) if len(energies) > 0 else 1.0
    
    # Find start and end
    # We use a simple threshold relative to max energy in the clip to be robust
    # But for silence removal often an absolute small value or relative to noise floor is better.
    # Here we stick to a simple heuristic as requested "simple silence removal".
    
    mask = energies > (max_energy * threshold)
    
    if not np.any(mask):
        return signal # Return original if everything is 'silence' (avoid empty)
        
    start_frame = np.argmax(mask)
    # find last true value
    end_frame = len(mask) - 1 - np.argmax(mask[::-1])
    
    start_sample = start_frame * frame_len
    end_sample = (end_frame + 1) * frame_len
    
    return signal[start_sample:end_sample]
