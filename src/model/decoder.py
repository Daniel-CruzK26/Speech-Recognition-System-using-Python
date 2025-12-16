import torch

def greedy_decoder(output, blank_label=0):
    """
    Decodes the output of the network using greedy decoding.
    
    Args:
        output (torch.Tensor): Output from the network (Batch, Time, Classes).
        blank_label (int): Index of the blank label.
        
    Returns:
        list: List of decoded indices for each batch item.
    """
    # Get max probability indices
    arg_maxes = torch.argmax(output, dim=2) # (Batch, Time)
    
    decodes = []
    
    for i in range(arg_maxes.shape[0]): # Iterate over batch
        seq = arg_maxes[i]
        decoded_seq = []
        prev_idx = -1
        
        for idx in seq:
            idx = idx.item()
            if idx != blank_label and idx != prev_idx:
                decoded_seq.append(idx)
            prev_idx = idx
            
        decodes.append(decoded_seq)
        
    return decodes

def text_transform(text, char_map):
    """Simple map from char to int"""
    return [char_map.get(c, 0) for c in text.lower()] # 0 usually unknown or blank, be careful

def int_to_text(labels, int_map):
    """Simple map from int to char"""
    return "".join([int_map.get(i, "") for i in labels])
