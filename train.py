import torch
import torch.nn as nn


def train_one_epoch(encoder, decoder, loader, optimizer, criterion,
                    model_type, device, forward_cnn_fn=None):
    encoder.train()
    decoder.train()
    total_loss = 0.0
    for batch_x, batch_y in loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        if model_type == 'ann':
            output = decoder(encoder(batch_x))
        else:
            output = forward_cnn_fn(encoder, decoder, batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def validate(encoder, decoder, loader, criterion,
             model_type, device, forward_cnn_fn=None):
    encoder.eval()
    decoder.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            if model_type == 'ann':
                output = decoder(encoder(batch_x))
            else:
                output = forward_cnn_fn(encoder, decoder, batch_x)
            total_loss += criterion(output, batch_y).item()
    return total_loss / len(loader)

def run_training(encoder, decoder, train_loader, test_loader,
                 model_type='ann', epochs=30, lr=1e-3, device='cpu',
                 forward_cnn_fn=None):
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), lr=lr
    )
    criterion = nn.MSELoss()
    train_losses, test_losses = [], []

    for epoch in range(epochs):
        t_loss = train_one_epoch(encoder, decoder, train_loader,
                                 optimizer, criterion, model_type,
                                 device, forward_cnn_fn)
        v_loss = validate(encoder, decoder, test_loader,
                          criterion, model_type, device, forward_cnn_fn)
        train_losses.append(t_loss)
        test_losses.append(v_loss)
        print(f"Epoch {epoch+1:>3}/{epochs} | Train: {t_loss:.5f} | Test: {v_loss:.5f}")

    return train_losses, test_losses