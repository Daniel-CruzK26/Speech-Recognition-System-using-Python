import numpy as np
import scipy.fftpack

def pre_emphasis(signal, coeff=0.97):
    """
    Apply pre-emphasis filter to the signal.
    """
    return np.append(signal[0], signal[1:] - coeff * signal[:-1])

def frame_signal(signal, frame_size=0.025, frame_stride=0.01, sample_rate=16000):
    """
    Split the signal into frames.
    """
    frame_length, frame_step = frame_size * sample_rate, frame_stride * sample_rate
    signal_length = len(signal)
    frame_length = int(round(frame_length))
    frame_step = int(round(frame_step))
    
    num_frames = int(np.ceil(float(np.abs(signal_length - frame_length)) / frame_step))
    
    pad_signal_length = num_frames * frame_step + frame_length
    z = np.zeros((pad_signal_length - signal_length))
    pad_signal = np.append(signal, z)
    
    indices = np.tile(np.arange(0, frame_length), (num_frames, 1)) + \
              np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_length, 1)).T
              
    frames = pad_signal[indices.astype(np.int32, copy=False)]
    return frames

def window_frames(frames):
    """
    Apply Hamming window to frames.
    """
    frames_count, frame_length = frames.shape
    hamming = np.hamming(frame_length)
    return frames * hamming

def power_spectrum(frames, NFFT=512):
    """
    Compute Power Spectrum of the frames.
    """
    mag_frames = np.absolute(np.fft.rfft(frames, NFFT))  # Magnitude of the FFT
    pow_frames = ((1.0 / NFFT) * ((mag_frames) ** 2))    # Power Spectrum
    return pow_frames

def mel_filter_bank(sample_rate, NFFT=512, nfilt=26):
    """
    Create Mel Filterbank matrix.
    """
    low_freq_mel = 0
    high_freq_mel = (2595 * np.log10(1 + (sample_rate / 2) / 700))  # Convert Hz to Mel
    mel_points = np.linspace(low_freq_mel, high_freq_mel, nfilt + 2)  # Equally spaced in Mel scale
    hz_points = (700 * (10**(mel_points / 2595) - 1))  # Convert Mel to Hz
    bin = np.floor((NFFT + 1) * hz_points / sample_rate)

    fbank = np.zeros((nfilt, int(np.floor(NFFT / 2 + 1))))
    
    for m in range(1, nfilt + 1):
        f_m_minus = int(bin[m - 1])
        f_m = int(bin[m])
        f_m_plus = int(bin[m + 1])

        for k in range(f_m_minus, f_m):
            fbank[m - 1, k] = (k - bin[m - 1]) / (bin[m] - bin[m - 1])
        for k in range(f_m, f_m_plus):
            fbank[m - 1, k] = (bin[m + 1] - k) / (bin[m + 1] - bin[m])
            
    return fbank

def extract_mfcc(signal, sample_rate, num_ceps=13, nfilt=26, NFFT=512):
    """
    Full pipeline to extract MFCCs.
    """
    # 1. Pre-emphasis
    signal = pre_emphasis(signal)
    
    # 2. Framing
    frames = frame_signal(signal, sample_rate=sample_rate)
    
    # 3. Windowing
    frames = window_frames(frames)
    
    # 4. Power Spectrum
    pow_frames = power_spectrum(frames, NFFT)
    
    # 5. Mel Filterbank
    fbank = mel_filter_bank(sample_rate, NFFT, nfilt)
    filter_banks = np.dot(pow_frames, fbank.T)
    filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)  # Numerical Stability
    filter_banks = 20 * np.log10(filter_banks)  # dB
    
    # 6. DCT (MFCC)
    mfcc = scipy.fftpack.dct(filter_banks, type=2, axis=1, norm='ortho')[:, 1 : (num_ceps + 1)]
    
    # 7. Liftering (Optional Sinusoidal Liftering) - skipping for simplicity as initially requested "basic" but high quality
    # standard practice often includes sinusoidal liftering, let's add it for "Engineered" feel? 
    # The prompt asked for specific modules, handled.
    
    return mfcc
