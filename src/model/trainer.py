import torch
import torch.nn as nn

def train(model, device, train_loader, criterion, optimizer, epoch, scheduler=None):
    model.train()
    data_len = len(train_loader.dataset)
    
    running_loss = 0.0
    
    for batch_idx, _data in enumerate(train_loader):
        spectrograms, labels, input_lengths, label_lengths = _data 
        spectrograms, labels = spectrograms.to(device), labels.to(device)

        optimizer.zero_grad()

        output = model(spectrograms)  # (Batch, Time, Class)
        output = output.transpose(0, 1) # (Time, Batch, Class)
        output = output.log_softmax(2)

        loss = criterion(output, labels, input_lengths, label_lengths)
        loss.backward()

        optimizer.step()
        if scheduler:
            scheduler.step()

        running_loss += loss.item()
        
        if batch_idx % 10 == 0 or batch_idx == len(train_loader) - 1:
            print(f"Train Epoch: {epoch} [{batch_idx * len(spectrograms)}/{data_len} "
                  f"({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}")

    return running_loss / len(train_loader)

def test(model, device, test_loader, criterion, decoder, target_decoder_fn=None):
    model.eval()
    test_loss = 0
    test_wer = []
    
    with torch.no_grad():
        for _data in test_loader:
            spectrograms, labels, input_lengths, label_lengths = _data 
            spectrograms, labels = spectrograms.to(device), labels.to(device)

            output = model(spectrograms)  # (Batch, Time, Cls)
            
            # Loss
            loss_output = output.transpose(0, 1).log_softmax(2)
            loss = criterion(loss_output, labels, input_lengths, label_lengths)
            test_loss += loss.item() # sum up batch loss

            # Decode
            decoded_preds = decoder(output)
            
            # Here we would calculate WER if we had target strings
            # For now, just print dimensions or log
            
    test_loss /= len(test_loader)
    print(f"\nTest set: Average loss: {test_loss:.4f}\n")
    return test_loss
