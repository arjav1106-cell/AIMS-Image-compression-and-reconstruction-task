import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# ─── plot 1: single model loss curve ─────────────────────────────────────────

def plot_single_loss(train_losses, test_losses, title='', save_path=None):
    """
    Simple train vs test loss for one model.
    Use this during development to sanity-check one run.

    Reading the curve:
    - train < test by large margin → overfitting
    - both high and flat           → underfitting (increase capacity/epochs)
    - test loss rises after epoch N → stop training at N (early stopping point)
    """
    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, train_losses, label='Train loss',     color='#378ADD', linewidth=1.8)
    ax.plot(epochs, test_losses,  label='Test loss',      color='#D85A30',
            linewidth=1.8, linestyle='--')

    # Annotate minimum test loss
    best_epoch = int(np.argmin(test_losses)) + 1
    best_val   = min(test_losses)
    ax.axvline(best_epoch, color='#D85A30', linewidth=0.8, linestyle=':')
    ax.annotate(f'best test\nepoch {best_epoch}\n{best_val:.5f}',
                xy=(best_epoch, best_val),
                xytext=(best_epoch + 1, best_val + (max(test_losses) - best_val) * 0.3),
                fontsize=8, color='#D85A30')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss')
    ax.set_title(title or 'Training vs test loss')
    ax.legend()
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.4f'))
    ax.grid(True, alpha=0.3, linewidth=0.5)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.close()


# ─── plot 2: all bottleneck sizes for one model type ─────────────────────────

def plot_bottleneck_comparison(results, model_type='ANN', save_path=None):
    """
    One subplot per bottleneck size, showing train and test loss.
    results dict structure (same as experiment_runner.py):
        results['ANN_bn16'] = {'train_losses': [...], 'test_losses': [...]}
        results['ANN_bn32'] = ...

    Reading this plot:
    - Compare how fast each bottleneck converges
    - Smaller bottleneck → higher final loss (expected — less info capacity)
    - A very small gap between train/test means good generalisation
    """
    keys = sorted(
        [k for k in results if k.startswith(model_type)],
        key=lambda k: int(k.split('bn')[1])
    )
    n = len(keys)
    if n == 0:
        print(f'No results found for model_type={model_type}')
        return

    fig, axes = plt.subplots(1, n, figsize=(n * 4, 3.5), sharey=True)
    if n == 1:
        axes = [axes]
    fig.suptitle(f'{model_type} — loss curves by bottleneck size', fontsize=13)

    for ax, key in zip(axes, keys):
        bn     = int(key.split('bn')[1])
        train  = results[key]['train_losses']
        test   = results[key]['test_losses']
        epochs = range(1, len(train) + 1)

        ax.plot(epochs, train, label='Train', color='#378ADD', linewidth=1.5)
        ax.plot(epochs, test,  label='Test',  color='#D85A30',
                linewidth=1.5, linestyle='--')
        ax.set_title(f'Z = {bn}', fontsize=11)
        ax.set_xlabel('Epoch', fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel('MSE Loss', fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.4f'))

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.close()


# ─── plot 3: ANN vs CNN final loss — bar chart comparison ────────────────────

def plot_model_comparison_bar(results, save_path=None):
    """
    Bar chart: final test loss for every (model, bottleneck) combination.
    Grouped by bottleneck size, colored by model type (ANN vs CNN).

    Reading this plot:
    - Lower bar = better reconstruction
    - CNN bars should be shorter than ANN at the same bottleneck
    - Gap between ANN and CNN widens at smaller bottlenecks (where spatial
      structure matters most)
    """
    bottlenecks = sorted(set(int(k.split('bn')[1]) for k in results))
    model_types  = ['ANN', 'CNN']
    colors       = {'ANN': '#378ADD', 'CNN': '#1D9E75'}

    x     = np.arange(len(bottlenecks))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4))

    for i, mtype in enumerate(model_types):
        vals = []
        for bn in bottlenecks:
            key = f'{mtype}_bn{bn}'
            if key in results:
                vals.append(results[key]['test_losses'][-1])
            else:
                vals.append(float('nan'))
        bars = ax.bar(x + i * width, vals, width,
                      label=mtype, color=colors[mtype], alpha=0.85)
        # value labels on top of each bar
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.0002,
                        f'{v:.4f}', ha='center', va='bottom', fontsize=7.5)

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([f'Z={bn}' for bn in bottlenecks])
    ax.set_ylabel('Final test MSE loss')
    ax.set_title('Final test loss: ANN vs CNN across bottleneck sizes')
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.close()


# ─── plot 4: all loss curves on one chart (overview) ─────────────────────────

def plot_all_test_curves(results, save_path=None):
    """
    Every model's test loss on one chart.
    ANN curves = solid lines, CNN curves = dashed.
    Bottleneck size encoded in color intensity (darker = larger bottleneck).

    Useful for:
    - Quick overview of which configuration converges best overall
    - Seeing whether CNN or ANN stabilizes faster
    """
    ann_keys = sorted([k for k in results if k.startswith('ANN')],
                      key=lambda k: int(k.split('bn')[1]))
    cnn_keys = sorted([k for k in results if k.startswith('CNN')],
                      key=lambda k: int(k.split('bn')[1]))

    ann_blues = ['#B5D4F4', '#85B7EB', '#378ADD', '#0C447C']
    cnn_teals = ['#9FE1CB', '#5DCAA5', '#1D9E75', '#085041']

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, key in enumerate(ann_keys):
        bn     = int(key.split('bn')[1])
        losses = results[key]['test_losses']
        color  = ann_blues[min(i, len(ann_blues) - 1)]
        ax.plot(range(1, len(losses) + 1), losses,
                label=f'ANN Z={bn}', color=color,
                linewidth=1.8, linestyle='-')

    for i, key in enumerate(cnn_keys):
        bn     = int(key.split('bn')[1])
        losses = results[key]['test_losses']
        color  = cnn_teals[min(i, len(cnn_teals) - 1)]
        ax.plot(range(1, len(losses) + 1), losses,
                label=f'CNN Z={bn}', color=color,
                linewidth=1.8, linestyle='--')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test MSE Loss')
    ax.set_title('Test loss — all models (ANN solid, CNN dashed)')
    ax.legend(fontsize=8, ncol=2, loc='upper right')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.4f'))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.close()