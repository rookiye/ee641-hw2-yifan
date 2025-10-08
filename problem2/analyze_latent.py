"""
Latent space analysis tools for hierarchical VAE.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def _collect_latents(model, data_loader, device='cpu', max_batches=1):
    model.eval()
    zs_low, zs_high, labels = [], [], []
    with torch.no_grad():
        for b, batch in enumerate(data_loader):
            x, y, _ = batch
            x = x.to(device)
            mu_low, logvar_low, z_low, mu_high, logvar_high, z_high = model.encode_hierarchy(x)
            zs_low.append(z_low.cpu())
            zs_high.append(z_high.cpu())
            labels.append(y.cpu())
            if max_batches is not None and (b + 1) >= max_batches:
                break
    return torch.cat(zs_low), torch.cat(zs_high), torch.cat(labels)

def visualize_latent_hierarchy(model, data_loader, device='cpu'):
    """
    Visualize the two-level latent space structure.
    
    TODO:
    1. Encode all data to get z_high and z_low
    2. Use t-SNE to visualize z_high (colored by genre)
    3. For each z_high cluster, show z_low variations
    4. Create hierarchical visualization
    """
    z_low, z_high, y = _collect_latents(model, data_loader, device)
    z_high_2d = TSNE(n_components=2, init='random', learning_rate='auto').fit_transform(z_high.numpy())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    sc = ax.scatter(z_high_2d[:, 0], z_high_2d[:, 1], c=y.numpy(), s=10, cmap='tab10')
    ax.set_title('t-SNE of z_high (colored by genre)')
    ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04); cb.set_label('Genre label')

    ax2 = axes[1]
    genres = torch.unique(y).tolist()
    variances = []
    for g in genres:
        zl_g = z_low[y == g]
        if zl_g.numel() == 0:
            variances.append(0.0)
        else:
            variances.append(zl_g.var(dim=0).mean().item())
    ax2.bar([str(g) for g in genres], variances)
    ax2.set_title('Average variance of z_low per genre')
    ax2.set_xlabel('Genre'); ax2.set_ylabel('Mean var(z_low)')
    fig.tight_layout()
    return fig

def interpolate_styles(model, pattern1, pattern2, n_steps=10, device='cpu'):
    """
    Interpolate between two drum patterns at both latent levels.
    
    TODO:
    1. Encode both patterns to get latents
    2. Interpolate z_high (style transition)
    3. Interpolate z_low (variation transition)
    4. Decode and visualize both paths
    5. Compare smooth vs abrupt transitions
    """
    model.eval()
    with torch.no_grad():
        x1 = pattern1.unsqueeze(0).to(device)
        x2 = pattern2.unsqueeze(0).to(device)
        mu_l1, lv_l1, z_l1, mu_h1, lv_h1, z_h1 = model.encode_hierarchy(x1)
        mu_l2, lv_l2, z_l2, mu_h2, lv_h2, z_h2 = model.encode_hierarchy(x2)

        ts = torch.linspace(0, 1, n_steps, device=device).unsqueeze(1)
        # Path A: interpolate z_high, keep z_low = z_l1
        z_high_path = (1 - ts) * z_h1 + ts * z_h2
        z_low_const = z_l1.repeat(n_steps, 1)
        logits_A = model.decode_hierarchy(z_high_path, z_low_const)
        patt_A = torch.sigmoid(logits_A).cpu()

        # Path B: keep z_high = z_h1, interpolate z_low
        z_low_path = (1 - ts) * z_l1 + ts * z_l2
        z_high_const = z_h1.repeat(n_steps, 1)
        logits_B = model.decode_hierarchy(z_high_const, z_low_path)
        patt_B = torch.sigmoid(logits_B).cpu()

    dens_B = patt_B.mean(dim=(1, 2)).numpy()
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    ax.plot(range(n_steps), dens_A, label='Interp z_high (style)')
    ax.plot(range(n_steps), dens_B, label='Interp z_low (variation)')
    ax.set_xlabel('Step'); ax.set_ylabel('Mean activation'); ax.legend()
    ax.set_title('Interpolation trajectories')
    return {'patterns_high': patt_A, 'patterns_low': patt_B, 'fig': fig}

def measure_disentanglement(model, data_loader, device='cpu'):
    """
    Measure how well the hierarchy disentangles style from variation.
    
    TODO:
    1. Group patterns by genre
    2. Compute z_high variance within vs across genres
    3. Compute z_low variance for same genre
    4. Return disentanglement metrics
    """
    z_low, z_high, y = _collect_latents(model, data_loader, device)
 
    z_high_global_var = z_high.var(dim=0).mean().item()

    genres = torch.unique(y).tolist()
    z_high_within = []
    z_low_within = []
    for g in genres:
        mask = (y == g)
        if mask.any():
            z_high_within.append(z_high[mask].var(dim=0).mean().item())
            z_low_within.append(z_low[mask].var(dim=0).mean().item())

    metrics = {
        'z_high_global_var': z_high_global_var,
        'z_high_within_var_mean': float(np.mean(z_high_within)) if z_high_within else 0.0,
        'z_low_within_var_mean': float(np.mean(z_low_within)) if z_low_within else 0.0,
        'num_genres': len(genres)
    }
    return metrics

def controllable_generation(model, genre_labels, device='cpu'):
    """
    Test controllable generation using the hierarchy.
    
    TODO:
    1. Learn genre embeddings in z_high space
    2. Generate patterns with specified genre
    3. Control complexity via z_low sampling temperature
    4. Evaluate genre classification accuracy
    """

    if not hasattr(model, '_z_high_centroids'):
        raise ValueError("Centroids not set. Run `fit_z_high_centroids(model, data_loader)` first.")

    def generate(genre_id, n=8, temperature=1.0):
        with torch.no_grad():
            z_high = model._z_high_centroids[genre_id].unsqueeze(0).to(device).repeat(n, 1)
            z_low = torch.randn(n, model.z_low_dim, device=device) * temperature
            logits = model.decode_hierarchy(z_high, z_low, temperature=1.0)
            return torch.sigmoid(logits).cpu()

    results = {}
    for gid in genre_labels.keys() if isinstance(genre_labels, dict) else range(len(genre_labels)):
        results[gid] = generate(gid, n=8, temperature=0.8)
    return results

def fit_z_high_centroids(model, data_loader, device='cpu', max_batches=3):
    model.eval()
    z_high_all, labels_all = [], []
    print(">>> Computing z_high centroids (debug mode)...")

    with torch.no_grad():
        for bi, (x, y, _) in enumerate(data_loader):
            print(f"[DEBUG] batch {bi} shape {x.shape}, contiguous={x.is_contiguous()}, dtype={x.dtype}, device={x.device}")
            print(f"unique shape of elements: {[p.shape for p in x] if isinstance(x, list) else 'ok'}")

            if max_batches is not None and bi >= max_batches:
                break
            x = x.to(device)
            try:
                _, _, _, _, _, z_high = model.encode_hierarchy(x)
            except Exception as e:
                print(f"Error at batch {bi}: {e}")
                continue
            print(f"[DEBUG] z_high shape: {z_high.shape}")
            z_high_all.append(z_high.cpu())
            labels_all.append(y.cpu())
            print(f"[DEBUG] collected {len(z_high_all)} batches so far")
    print(">>> Loop finished")

    if not z_high_all:
        print("No z_high collected!")
        return {}

    z_high_all = torch.cat(z_high_all)
    labels_all = torch.cat(labels_all)
    print(f"[DEBUG] concatenated shape: {z_high_all.shape}")

    centroids = {}
    for gid in torch.unique(labels_all).tolist():
        mask = (labels_all == gid)
        centroids[gid] = z_high_all[mask].mean(dim=0)
    model._z_high_centroids = {k: v.to(device) for k, v in centroids.items()}
    print(f"✔ Stored {len(centroids)} z_high centroids.")
    return model._z_high_centroids


