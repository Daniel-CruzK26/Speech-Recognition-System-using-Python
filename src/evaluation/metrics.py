import numpy as np

def levenshtein_distance(ref, hyp):
    """
    Calculates Levenshtein distance between two sequences.
    """
    m = len(ref)
    n = len(hyp)
    d = np.zeros((m + 1, n + 1), dtype=np.int32)
    
    for i in range(m + 1):
        d[i, 0] = i
    for j in range(n + 1):
        d[0, j] = j
        
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref[i - 1] == hyp[j - 1]:
                cost = 0
            else:
                cost = 1
            d[i, j] = min(d[i - 1, j] + 1,      # deletion
                          d[i, j - 1] + 1,      # insertion
                          d[i - 1, j - 1] + cost) # substitution
                          
    return d[m, n]

def calculate_wer(reference, hypothesis):
    """
    Calculate Word Error Rate.
    Reference and hypothesis should be lists of words (strings).
    """
    distance = levenshtein_distance(reference, hypothesis)
    if len(reference) == 0:
        return float('inf') if len(hypothesis) > 0 else 0.0
    return float(distance) / len(reference)

def calculate_cer(reference, hypothesis):
    """
    Calculate Character Error Rate.
    Reference and hypothesis should be strings or lists of characters.
    """
    # If strings, list() converts to list of chars
    reference = list(reference) if isinstance(reference, str) else reference
    hypothesis = list(hypothesis) if isinstance(hypothesis, str) else hypothesis
    
    distance = levenshtein_distance(reference, hypothesis)
    if len(reference) == 0:
        return float('inf') if len(hypothesis) > 0 else 0.0
    return float(distance) / len(reference)
