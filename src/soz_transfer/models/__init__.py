import torch
from torch import nn


class MGCN(nn.Module):
    def __init__(self, d_in=8, d_h1=64, d_h2=32, d_proj=32, n_roi=40, dropout=0.5):
        super().__init__()
        self.n_roi = n_roi
        self.W1 = nn.Linear(d_in, d_h1)
        self.dropout1 = nn.Dropout(dropout)
        self.W2 = nn.Linear(d_h1, d_h2)
        self.dropout2 = nn.Dropout(dropout)
        self.proj = nn.Linear(d_in + d_h2, d_proj)
        self.classifier = nn.Sequential(nn.Linear(d_proj, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 2))

    def forward(self, H, x, T, A_fc, A_sc):
        h1 = self.dropout1(torch.relu(self.W1(A_fc @ H)))
        h2 = self.dropout2(torch.relu(self.W2(A_sc @ h1)))
        z = torch.relu(self.proj(torch.cat([x, T @ h2], dim=1)))
        return self.classifier(z)


class MLP(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.proj = nn.Linear(8, 32)
        self.classifier = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 2))

    def forward(self, x):
        return self.classifier(torch.relu(self.proj(x)))
