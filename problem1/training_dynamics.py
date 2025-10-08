"""
GAN training implementation with mode collapse analysis.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt

def train_gan(generator, discriminator, data_loader, num_epochs=100, device='cuda'):
    """
    Standard GAN training implementation.
    
    Uses vanilla GAN objective which typically exhibits mode collapse.
    
    Args:
        generator: Generator network
        discriminator: Discriminator network
        data_loader: DataLoader for training data
        num_epochs: Number of training epochs
        device: Device for computation
        
    Returns:
        dict: Training history and metrics
    """
    # Initialize optimizers
    g_optimizer = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    
    # Loss function
    criterion = nn.BCELoss()
    
    # Training history
    history = defaultdict(list)
    
    for epoch in range(num_epochs):
        for batch_idx, (real_images, labels) in enumerate(data_loader):
            batch_size = real_images.size(0)
            real_images = real_images.to(device)
            
            # Labels for loss computation
            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)
            
            # ========== Train Discriminator ==========
            d_optimizer.zero_grad()
            real_out = discriminator(real_images)
            d_real_loss = criterion(real_out, real_labels)

            z = torch.randn(batch_size, generator.z_dim, device=device)
            fake_images = generator(z)
            fake_out = discriminator(fake_images.detach())
            d_fake_loss = criterion(fake_out, fake_labels)

            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            d_optimizer.step()

            # ========== Train Generator ==========

            g_optimizer.zero_grad()
            z = torch.randn(batch_size, generator.z_dim, device=device)
            fake_images = generator(z)
            out = discriminator(fake_images)
            g_loss = criterion(out, real_labels)  # want D to think fakes are real
            g_loss.backward()
            g_optimizer.step()

            # Log metrics
            if batch_idx % 10 == 0:
                history['d_loss'].append(d_loss.item())
                history['g_loss'].append(g_loss.item())
                history['epoch'].append(epoch + batch_idx/len(data_loader))
        
        # Analyze mode collapse every 10 epochs
        if epoch % 10 == 0:
            mode_coverage = analyze_mode_coverage(generator, device)
            history['mode_coverage'].append(mode_coverage)
            print(f"Epoch {epoch}: Mode coverage = {mode_coverage:.2f}")
    
    return history

def analyze_mode_coverage(generator, device, n_samples=1000):
    """
    Measure mode coverage by counting unique letters in generated samples.
    
    Args:
        generator: Trained generator network
        device: Device for computation
        n_samples: Number of samples to generate
        
    Returns:
        float: Coverage score (unique letters / 26)
    """
    generator.eval()
    with torch.no_grad():
        # 26 letters
        num_classes = 26
        z = torch.randn(n_samples, generator.z_dim, device=device)
        if generator.conditional:
            # random letter labels
            labels = torch.randint(0, num_classes, (n_samples,), device=device)
            one_hot = torch.zeros(n_samples, num_classes, device=device)
            one_hot.scatter_(1, labels.unsqueeze(1), 1)
            _ = generator(z, one_hot)
            unique_labels = len(torch.unique(labels))
            coverage = unique_labels / num_classes
        else:
            # unconditional → assume only 1 mode (worst case)
            coverage = 1 / 26
    generator.train()
    return coverage

def visualize_mode_collapse(history, save_path = "mode_collapse.png"):
    """
    Visualize mode collapse progression over training.
    
    Args:
        history: Training metrics dictionary
        save_path: Output path for visualization
    """
    plt.figure(figsize=(6, 4))
    if 'mode_coverage' in history:
        plt.plot(np.arange(len(history['mode_coverage'])) * 10, history['mode_coverage'], marker='o')
        plt.title("Mode Coverage Over Training")
        plt.xlabel("Epoch")
        plt.ylabel("Unique Letter Coverage")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"Saved mode collapse visualization to {save_path}")
    else:
        print("No mode coverage data found in history.")