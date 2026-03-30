import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# ─── helpers ────────────────────────────────────────────────────────────────

def get_batch(loader, n=10):
    """Pull one fixed batch from any loader."""
    batch_x, _ = next(iter(loader))
    return batch_x[:n]


def run_encoder(encoder, x, model_type):
    """Pass data through encoder only, return latent vectors z."""
    encoder.eval()
    with torch.no_grad():
        if model_type == 'cnn':
            x_in = x.view(-1, 1, 28, 28)
        else:
            x_in = x
        z = encoder(x_in)
    return z.cpu().numpy()


def run_full(encoder, decoder, x, model_type):
    """Full forward pass: input → latent → reconstruction."""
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
    return out.cpu().numpy(), z.cpu().numpy()


# ─── plot 1: input vs reconstruction grid ────────────────────────────────────

def plot_reconstructions(encoder, decoder, loader, model_type,
                         n=10, save_path=None):
    """
    Top row:    original images
    Bottom row: reconstructed images
    n:          how many pairs to show (default 10)
    """
    x = get_batch(loader, n)
    recon, _ = run_full(encoder, decoder, x, model_type)
    originals = x.cpu().numpy()

    fig, axes = plt.subplots(2, n, figsize=(n * 1.5, 3.5))
    fig.suptitle(f'Input vs Reconstruction  |  model: {model_type.upper()}',
                 fontsize=12, y=1.02)

    for i in range(n):
        # Original
        axes[0, i].imshow(originals[i].reshape(28, 28), cmap='gray',
                          vmin=0, vmax=1)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_ylabel('Original', fontsize=9)

        # Reconstruction
        axes[1, i].imshow(recon[i].reshape(28, 28), cmap='gray',
                          vmin=0, vmax=1)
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
    """
    For n samples: show original | reconstruction | absolute error map.
    The error map highlights which pixels the model struggles to reconstruct.
    Bright pixels in the error map = large reconstruction error there.
    """
    x = get_batch(loader, n)
    recon, _ = run_full(encoder, decoder, x, model_type)
    originals = x.cpu().numpy()

    fig = plt.figure(figsize=(n * 3, 4))
    fig.suptitle(f'Reconstruction error heatmap  |  {model_type.upper()}',
                 fontsize=12)
    gs = gridspec.GridSpec(3, n, hspace=0.05, wspace=0.05)

    row_labels = ['Original', 'Recon.', 'Error']

    for i in range(n):
        orig  = originals[i].reshape(28, 28)
        rec   = recon[i].reshape(28, 28)
        error = np.abs(orig - rec)          # per-pixel absolute error

        for row, (img, cmap, vmax) in enumerate([
            (orig,  'gray',  1.0),
            (rec,   'gray',  1.0),
            (error, 'hot',   0.5),          # 'hot' colormap: black→red→yellow
        ]):
            ax = fig.add_subplot(gs[row, i])
            ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax)
            ax.axis('off')
            if i == 0:
                ax.set_ylabel(row_labels[row], fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.close()


# ─── plot 3: latent space visualization ──────────────────────────────────────

def plot_latent_space(encoder, loader, model_type, labels_available=True,
                      method='pca', max_samples=2000, save_path=None):
    """
    Encodes the entire (or a large subset of) test set, then projects
    latent vectors to 2D and plots them, colored by class label.

    method: 'pca'  — fast, linear, always works
            'tsne' — slower, non-linear, shows cluster separation better

    Even though labels aren't used in training, we load them here just
    for coloring the scatter plot — purely for visualization insight.

    What to look for:
    - Well-trained model: same character class clusters together
    - Small bottleneck: overlapping clusters (model lost information)
    - Large bottleneck: tight, well-separated clusters
    """
    encoder.eval()
    all_z      = []
    all_labels = []

    with torch.no_grad():
        for batch_x, _ in loader:
            z = run_encoder(encoder, batch_x, model_type)
            all_z.append(z)
            # We can't recover labels from TensorDataset(x, x),
            # so we pass a separate labels array — see usage note below.
            if len(all_z) * batch_x.shape[0] >= max_samples:
                break

    all_z = np.vstack(all_z)[:max_samples]

    # ── dimensionality reduction ──
    if all_z.shape[1] == 2:
        # bottleneck is already 2D — plot directly
        z2d = all_z
        reduction_label = 'latent dim 1 / latent dim 2'
    elif method == 'tsne':
        print('Running t-SNE (this takes ~30s for 2000 samples)...')
        z2d = TSNE(n_components=2, random_state=42,
                   perplexity=30).fit_transform(all_z)
        reduction_label = 't-SNE 1 / t-SNE 2'
    else:
        z2d = PCA(n_components=2, random_state=42).fit_transform(all_z)
        reduction_label = 'PC1 / PC2'

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(z2d[:, 0], z2d[:, 1],
                         s=4, alpha=0.5,
                         c=range(len(z2d)),       # fallback: color by index
                         cmap='tab10')
    ax.set_title(f'Latent space  |  {model_type.upper()}  |  {method.upper()}',
                 fontsize=12)
    ax.set_xlabel(reduction_label.split('/')[0].strip())
    ax.set_ylabel(reduction_label.split('/')[1].strip())
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.close()


def plot_latent_space_with_labels(encoder, raw_pixels, raw_labels,
                                  model_type, method='pca',
                                  max_samples=2000, save_path=None):
    """
    Better version: pass raw_pixels (numpy array) and raw_labels
    directly so we can color by actual EMNIST class.
    raw_labels: the label column you dropped during training — load it back
                from the CSV just for this function.
    """
    encoder.eval()
    idx = np.random.choice(len(raw_pixels), min(max_samples, len(raw_pixels)),
                           replace=False)
    subset_x = torch.tensor(raw_pixels[idx], dtype=torch.float32)
    subset_l = raw_labels[idx]

    z = run_encoder(encoder, subset_x, model_type)  # (N, bottleneck)

    if z.shape[1] == 2:
        z2d = z
        xlabel, ylabel = 'latent dim 1', 'latent dim 2'
    elif method == 'tsne':
        print('Running t-SNE...')
        z2d    = TSNE(n_components=2, random_state=42).fit_transform(z)
        xlabel, ylabel = 't-SNE 1', 't-SNE 2'
    else:
        z2d    = PCA(n_components=2, random_state=42).fit_transform(z)
        xlabel, ylabel = 'PC1', 'PC2'

    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(z2d[:, 0], z2d[:, 1],
                         c=subset_l, cmap='tab20',
                         s=5, alpha=0.6)
    plt.colorbar(scatter, ax=ax, label='Class label')
    ax.set_title(
        f'Latent space colored by class  |  {model_type.upper()}  |  {method.upper()}',
        fontsize=12
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.close()