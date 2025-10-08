"""
Hierarchical VAE for drum pattern generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class HierarchicalDrumVAE(nn.Module):
    def __init__(self, z_high_dim=4, z_low_dim=12):
        """
        Two-level VAE for drum patterns.
        
        The architecture uses a hierarchy of latent variables where z_high
        encodes style/genre information and z_low encodes pattern variations.
        
        Args:
            z_high_dim: Dimension of high-level latent (style)
            z_low_dim: Dimension of low-level latent (variation)
        """
        super().__init__()
        self.z_high_dim = z_high_dim
        self.z_low_dim = z_low_dim
        
        # Encoder: pattern → z_low → z_high
        # We use 1D convolutions treating the pattern as a sequence
        self.encoder_low = nn.Sequential(
            nn.Conv1d(9, 32, kernel_size=3, padding=1),  # [16, 9] → [16, 32]
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),  # → [8, 64]
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),  # → [4, 128]
            nn.ReLU(),
            nn.Flatten()  # → [512]
        )
        
        # Low-level latent parameters
        self.fc_mu_low = nn.Linear(512, z_low_dim)
        self.fc_logvar_low = nn.Linear(512, z_low_dim)
        
        # Encoder from z_low to z_high
        self.encoder_high = nn.Sequential(
            nn.Linear(z_low_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # High-level latent parameters
        self.fc_mu_high = nn.Linear(32, z_high_dim)
        self.fc_logvar_high = nn.Linear(32, z_high_dim)
        
        # Decoder: z_high → z_low → pattern
        # Mirror the encoder structure
        # Use transposed convolutions for upsampling
        self.decoder_fc = nn.Linear(z_low_dim + z_high_dim, 128 * 4)
        self.dec_deconv1 = nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1)
        self.dec_deconv2 = nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1)
        self.dec_out = nn.Conv1d(32, 9, kernel_size=3, padding=1)

    def encode_hierarchy(self, x):
        """
        Encode pattern to both latent levels.
        Args:
            x: Drum patterns [batch_size, 16, 9]
        Returns:
            mu_low, logvar_low, z_low, mu_high, logvar_high, z_high
        """
        x = x.to(dtype=torch.float32, device=next(self.parameters()).device)
        if x.shape[1] != 9:
            x = x.transpose(1, 2).contiguous()


        # --- low-level encoding ---
        h = self.encoder_low(x)
        mu_low = self.fc_mu_low(h)
        logvar_low = self.fc_logvar_low(h)
        z_low = self.reparameterize(mu_low, logvar_low)

        # --- high-level encoding ---
        h_high = self.encoder_high(z_low)
        mu_high = self.fc_mu_high(h_high)
        logvar_high = self.fc_logvar_high(h_high)
        z_high = self.reparameterize(mu_high, logvar_high)

        return mu_low, logvar_low, mu_high, logvar_high, z_low, z_high

    
    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick for sampling.
        
        TODO: Implement
        z = mu + eps * std where eps ~ N(0,1)
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode_hierarchy(self, z_high, z_low=None, temperature=1.0):
        """
        Decode from latent variables to pattern.
        
        Args:
            z_high: High-level latent code
            z_low: Low-level latent code (if None, sample from prior)
            temperature: Temperature for binary output (lower = sharper)
            
        Returns:
            pattern_logits: Logits for binary pattern [batch, 16, 9]
        """
        if z_low is None:
            z_low = torch.randn(z_high.size(0), self.z_low_dim, device=z_high.device)
        z = torch.cat([z_low, z_high], dim=-1)
        h = self.decoder_fc(z).view(-1, 128, 4)
        h = F.relu(self.dec_deconv1(h))
        h = F.relu(self.dec_deconv2(h))
        logits = self.dec_out(h).transpose(1, 2)  # [B,16,9]
        if temperature != 1.0:
            logits = logits / temperature
        return logits
    
    def forward(self, x, beta=1.0):
        """
        Full forward pass with loss computation.
        
        Args:
            x: Input patterns [batch_size, 16, 9]
            beta: KL weight for beta-VAE (use < 1 to prevent collapse)
            
        Returns:
            recon: Reconstructed patterns
            mu_low, logvar_low, mu_high, logvar_high: Latent parameters
        """
        # TODO: Encode, decode, compute losses
        mu_low, logvar_low, z_low, mu_high, logvar_high, z_high = self.encode_hierarchy(x)
        logits = self.decode_hierarchy(z_high, z_low)
        recon = torch.sigmoid(logits)

        # Reconstruction loss
        bce = F.binary_cross_entropy_with_logits(logits, x.float(), reduction='mean')

        # KL terms
        kl_low = -0.5 * torch.mean(1 + logvar_low - mu_low.pow(2) - logvar_low.exp())
        kl_high = -0.5 * torch.mean(1 + logvar_high - mu_high.pow(2) - logvar_high.exp())
        loss = bce + beta * (kl_low + kl_high)

        return recon, mu_low, logvar_low, mu_high, logvar_high, loss
