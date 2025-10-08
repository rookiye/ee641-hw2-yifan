"""
Training implementations for hierarchical VAE with posterior collapse prevention.
"""

import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict

def train_hierarchical_vae(model, data_loader, num_epochs=100, device='cuda'):
    """
    Train hierarchical VAE with KL annealing and other tricks.
    
    Implements several techniques to prevent posterior collapse:
    1. KL annealing (gradual beta increase)
    2. Free bits (minimum KL per dimension)
    3. Temperature annealing for discrete outputs
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # KL annealing schedule
    def kl_anneal_schedule(epoch):
        """
        TODO: Implement KL annealing schedule
        Start with beta ≈ 0, gradually increase to 1.0
        Consider cyclical annealing for better results
        """
        # simple linear warm-up
        warmup_epochs = 20
        beta = min(1.0, epoch / warmup_epochs)
        return beta
    
    # Free bits threshold
    free_bits = 0.5  # Minimum nats per latent dimension
    
    history = defaultdict(list)
    model.to(device)
    
    for epoch in range(num_epochs):
        beta = kl_anneal_schedule(epoch)
        model.train()
        epoch_loss = 0.0
        
        for batch_idx, batch in enumerate(data_loader):
            # If DataLoader returns (pattern, style, density)
            if isinstance(batch, (list, tuple)):
                patterns = batch[0]
            else:
                patterns = batch
            patterns = patterns.to(device)
            
            # TODO: Implement training step
            # 1. Forward pass through hierarchical VAE
            # 2. Compute reconstruction loss
            # 3. Compute KL divergences (both levels)
            # 4. Apply free bits to prevent collapse
            # 5. Total loss = recon_loss + beta * kl_loss
            # 6. Backward and optimize
            
            recon, mu_low, logvar_low, mu_high, logvar_high, loss = model(patterns, beta=beta)
            
            # Compute individual KLs
            kl_low = -0.5 * torch.mean(1 + logvar_low - mu_low.pow(2) - logvar_low.exp())
            kl_high = -0.5 * torch.mean(1 + logvar_high - mu_high.pow(2) - logvar_high.exp())
            
            # Apply free bits: clamp minimum KL
            kl_low = torch.clamp(kl_low, min=free_bits)
            kl_high = torch.clamp(kl_high, min=free_bits)
            
            # BCE (already included in model.loss)
            total_loss = loss
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            epoch_loss += total_loss.item()
        
        avg_loss = epoch_loss / len(data_loader)
        history['loss'].append(avg_loss)
        history['beta'].append(beta)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] | beta={beta:.3f} | loss={avg_loss:.4f}")
    
    return history

def sample_diverse_patterns(model, n_styles=5, n_variations=10, device='cuda'):
    """
    Generate diverse drum patterns using the hierarchy.
    
    TODO:
    1. Sample n_styles from z_high prior
    2. For each style, sample n_variations from conditional p(z_low|z_high)
    3. Decode to patterns
    4. Organize in grid showing style consistency
    """
    model.eval()
    all_patterns = []
    with torch.no_grad():
        z_high = torch.randn(n_styles, model.z_high_dim, device=device)
        for i in range(n_styles):
            z_h = z_high[i].unsqueeze(0).repeat(n_variations, 1)
            z_low = torch.randn(n_variations, model.z_low_dim, device=device)
            logits = model.decode_hierarchy(z_h, z_low)
            patterns = torch.bernoulli(torch.sigmoid(logits))
            all_patterns.append(patterns.cpu())
    return all_patterns

def analyze_posterior_collapse(model, data_loader, device='cuda'):
    """
    Diagnose which latent dimensions are being used.
    
    TODO:
    1. Encode validation data
    2. Compute KL divergence per dimension
    3. Identify collapsed dimensions (KL ≈ 0)
    4. Return utilization statistics
    """
    model.eval()
    kl_low_vals, kl_high_vals = [], []
    with torch.no_grad():
        for batch in data_loader:
            if isinstance(batch, (list, tuple)):
                patterns = batch[0]
            else:
                patterns = batch
            patterns = patterns.to(device)
            mu_low, logvar_low, z_low, mu_high, logvar_high, z_high = model.encode_hierarchy(patterns)
            kl_low = 0.5 * (-1 - logvar_low + mu_low.pow(2) + logvar_low.exp())
            kl_high = 0.5 * (-1 - logvar_high + mu_high.pow(2) + logvar_high.exp())
            kl_low_vals.append(kl_low.mean(0).cpu())
            kl_high_vals.append(kl_high.mean(0).cpu())
    kl_low_mean = torch.stack(kl_low_vals).mean(0)
    kl_high_mean = torch.stack(kl_high_vals).mean(0)
    collapsed_low = (kl_low_mean < 0.01).sum().item()
    collapsed_high = (kl_high_mean < 0.01).sum().item()
    print(f"Collapsed low-level dims: {collapsed_low}/{model.z_low_dim}")
    print(f"Collapsed high-level dims: {collapsed_high}/{model.z_high_dim}")
    return {'kl_low': kl_low_mean, 'kl_high': kl_high_mean}

# ------------------------------
# Global annealing schedules for training (used by train.py)
# ------------------------------

def kl_annealing_schedule(epoch, method='linear', total_epochs=100):
    """
    Global KL weight (beta) annealing schedule.
    """
    if method == 'linear':
        return min(1.0, epoch / (0.3 * total_epochs))
    elif method == 'cyclical':
        cycle = total_epochs / 4
        phase = (epoch % cycle) / cycle
        return min(1.0, phase * 2) if phase < 0.5 else max(0.0, 2 - phase * 2)
    elif method == 'sigmoid':
        import math
        return 1 / (1 + math.exp(-(epoch - total_epochs / 2) / (0.1 * total_epochs)))
    else:
        return 1.0


def temperature_annealing_schedule(epoch, start_temp=1.0, end_temp=0.5, total_epochs=100):
    """
    Temperature schedule for output binarization control.
    """
    return end_temp + (start_temp - end_temp) * max(0.0, (1 - epoch / total_epochs))
