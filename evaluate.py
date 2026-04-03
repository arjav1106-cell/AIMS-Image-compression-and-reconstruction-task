import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─── helpers ────────────────────────────────────────────────────────────────

def get_batch(loader, n=10):
    batch_x, _ = next(iter(loader))
    return batch_x[:n]

def run_encoder(encoder, x, model_type):
    encoder.eval()
    with torch.no_grad():
        x_in = x.view(-1, 1, 28, 28) if model_type == 'cnn' else x
        z = encoder(x_in)
    return z

def run_decoder(decoder, z):
    decoder.eval()
    with torch.no_grad():
        out = decoder(z)
    return out

def run_full(encoder, decoder, x, model_type):
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        if model_type == 'cnn':
            x_in = x.view(-1, 1, 28, 28)
            z    = encoder(x_in)
            out  = decoder(z).view(-1, 784)
        else:
            z   = encoder(x)
            out = decoder(z)
    return out.cpu().numpy(), z

# ─── plot 1: input vs reconstruction grid ────────────────────────────────────

def plot_reconstructions(encoder, decoder, loader, model_type,
                         n=10, save_path=None):
    x = get_batch(loader, n)
    recon, _ = run_full(encoder, decoder, x, model_type)
    originals = x.cpu().numpy()

    fig, axes = plt.subplots(2, n, figsize=(n * 1.5, 3.5))
    fig.suptitle(f'Input vs Reconstruction  |  {model_type.upper()}', fontsize=12)

    for i in range(n):
        axes[0, i].imshow(originals[i].reshape(28, 28), cmap='gray', vmin=0, vmax=1)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_ylabel('Original', fontsize=9)

        axes[1, i].imshow(recon[i].reshape(28, 28), cmap='gray', vmin=0, vmax=1)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_ylabel('Reconstructed', fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.close()

# ─── plot 2: per-pixel error heatmap ─────────────────────────────────────────

def plot_error_heatmap(encoder, decoder, loader, model_type,
                       n=5, save_path=None):
    x = get_batch(loader, n)
    recon, _ = run_full(encoder, decoder, x, model_type)
    originals = x.cpu().numpy()

    fig = plt.figure(figsize=(n * 3, 4))
    fig.suptitle(f'Reconstruction error heatmap  |  {model_type.upper()}', fontsize=12)
    gs = gridspec.GridSpec(3, n, hspace=0.05, wspace=0.05)

    for i in range(n):
        orig  = originals[i].reshape(28, 28)
        rec   = recon[i].reshape(28, 28)
        error = np.abs(orig - rec)

        for row, (img, cmap, vmax) in enumerate([
            (orig,  'gray', 1.0),
            (rec,   'gray', 1.0),
            (error, 'hot',  0.5),
        ]):
            ax = fig.add_subplot(gs[row, i])
            ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax)
            ax.axis('off')
            if i == 0:
                ax.set_ylabel(['Original','Recon.','Error'][row], fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.close()

# ─── plot 3: latent space operations ─────────────────────────────────────────
# Pass encoded vectors through operations, then decode and visualize.
# The original pipeline is never touched — all ops work on a copy.

def _decode_and_show(decoder, z_modified, label, ax_row, n):
    """Decode a batch of modified latent vectors and draw them into ax_row."""
    decoder.eval()
    with torch.no_grad():
        out = decoder(z_modified).cpu().numpy()
    for i in range(n):
        ax_row[i].imshow(out[i].reshape(28, 28), cmap='gray', vmin=0, vmax=1)
        ax_row[i].axis('off')
    ax_row[0].set_ylabel(label, fontsize=8)

def plot_latent_operations(encoder, decoder, loader, model_type,
                           n=8, noise_std=0.5, save_path=None):
    """
    For n images, encodes them to latent vectors, then:

    Row 0 — originals
    Row 1 — normal reconstruction  (baseline)
    Row 2 — add Gaussian noise to z, then decode
    Row 3 — subtract z of image[i] from z of image[i+1], then decode
    Row 4 — add z of image[i] and z of image[i+1], then decode
    Row 5 — interpolate between z[0] and z[n-1] across n steps

    All operations happen on a .clone() of z — the encoder/decoder
    weights and the original forward pass are completely unchanged.
    """
    # need n+1 samples so subtraction/addition pairs never go out of bounds
    batch_x = get_batch(loader, n + 1)
    _, z_raw = run_full(encoder, decoder, batch_x, model_type)

    # z_raw is a tensor — take the first n for display, keep n+1 for ops
    z = z_raw[:n + 1].clone()        # safe copy, original pipeline untouched

    fig, axes = plt.subplots(6, n, figsize=(n * 1.6, 10))
    fig.suptitle(
        f'Latent space operations  |  {model_type.upper()}  |  noise_std={noise_std}',
        fontsize=11
    )

    originals = batch_x[:n].cpu().numpy()

    # row 0: originals
    for i in range(n):
        axes[0, i].imshow(originals[i].reshape(28, 28), cmap='gray', vmin=0, vmax=1)
        axes[0, i].axis('off')
    axes[0, 0].set_ylabel('Original', fontsize=8)

    # row 1: normal reconstruction
    _decode_and_show(decoder, z[:n], 'Normal recon', axes[1], n)

    # row 2: add Gaussian noise to each z
    z_noisy = z[:n].clone()
    z_noisy += torch.randn_like(z_noisy) * noise_std
    _decode_and_show(decoder, z_noisy, f'+ noise σ={noise_std}', axes[2], n)

    # row 3: subtract z[i+1] from z[i]  →  z[i] - z[i+1]
    z_sub = z[:n].clone() - z[1:n + 1].clone()
    _decode_and_show(decoder, z_sub, 'z[i] − z[i+1]', axes[3], n)

    # row 4: add z[i] + z[i+1]
    z_add = z[:n].clone() + z[1:n + 1].clone()
    _decode_and_show(decoder, z_add, 'z[i] + z[i+1]', axes[4], n)

    # row 5: interpolate between z[0] and z[n-1] in n steps
    z_interp = torch.zeros_like(z[:n])
    for i in range(n):
        alpha = i / (n - 1)
        z_interp[i] = (1 - alpha) * z[0].clone() + alpha * z[n - 1].clone()
    _decode_and_show(decoder, z_interp, 'interpolate z[0]→z[n-1]', axes[5], n)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.close()