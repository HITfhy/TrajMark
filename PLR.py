import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.embed = nn.Embedding(1000, dim)

    def forward(self, t):
        return self.embed(t)


class GuidanceNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.time_embed = TimeEmbedding(128)

        
        self.conv = nn.Sequential(
            nn.Conv2d(8 + 128, 128, 3, padding=1),
            nn.GroupNorm(8, 128),  
            nn.ReLU(),
            nn.Dropout2d(0.1),  

            nn.Conv2d(128, 256, 3, padding=1),
            nn.GroupNorm(8, 256),
            nn.ReLU(),
            nn.Dropout2d(0.1),

            nn.Conv2d(256, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(),
            nn.Dropout2d(0.1),

            nn.Conv2d(128, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),

            nn.Conv2d(64, 8, 3, padding=1)
        )

        
        self.residual_conv = nn.Conv2d(8 + 128, 8, 1)

    def forward(self, z_t, t):
        B, C, H, W = z_t.shape  
        t_embed = self.time_embed(t) 
        t_map = t_embed.unsqueeze(-1).unsqueeze(-1)
        t_map = t_map.expand(B, 128, H, W)
        x = torch.cat([z_t, t_map], dim=1)
        delta = self.conv(x)
        residual = self.residual_conv(x)
        return delta + residual