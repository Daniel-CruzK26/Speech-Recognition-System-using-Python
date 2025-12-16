import torch
import torch.nn as nn
import torch.nn.functional as F

class SpeechRecognitionModel(nn.Module):
    def __init__(self, n_cnn_layers, n_rnn_layers, rnn_dim, n_class, n_feats, stride=2, dropout=0.1):
        super(SpeechRecognitionModel, self).__init__()
        
        # Simple CNN layer to extract features initially (optional but common)
        # Using a simple fully connected or CNN can help. 
        # Let's stick to a solid RNN baseline as requested.
        
        self.n_cnn_layers = n_cnn_layers
        self.n_rnn_layers = n_rnn_layers
        self.rnn_dim = rnn_dim
        
        # Layer Normalization
        self.layer_norm = nn.LayerNorm(n_feats)
        
        # Bidirectional GRU/LSTM
        self.rnn = nn.GRU(
            input_size=n_feats,
            hidden_size=rnn_dim,
            num_layers=n_rnn_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_rnn_layers > 1 else 0
        )
        
        # Classifier
        self.classifier = nn.Linear(rnn_dim * 2, n_class)
        
    def forward(self, x):
        # x: (Batch, Time, Feats)
        x = self.layer_norm(x)
        
        x, _ = self.rnn(x)
        
        x = self.classifier(x)
        
        # Log Softmax for CTC Loss
        # Output format required for CTC Loss in PyTorch: (Time, Batch, Class) if using CTCLoss defaults,
        # but often easier to keep (Batch, Time, Class) and transpose/permute before loss function.
        # We will keep (Batch, Time, Class) here and handle data format in trainer.
        return x
