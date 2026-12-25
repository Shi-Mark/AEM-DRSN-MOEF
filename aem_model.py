import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

PARAMS = (
    (64, 0.12, 0.05, 0.0015, 96),
    (64, 0.25, 0.10, 0.0005, 32),
    (96, 0.15, 0.08, 0.0015, 96),
)


class Block(nn.Module):
    def __init__(self, size, width, threshold):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(size, width), nn.BatchNorm1d(width),
                                    nn.ReLU(), nn.Softshrink(threshold))
        self.skip = nn.Linear(size, width)

    def forward(self, x):
        return self.layers(x) + self.skip(x)


def fit(x, y, train, params, seed):
    torch.manual_seed(seed)
    width, drop, threshold, lr, batch = params
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    pipe.fit(x[train])
    inputs = torch.tensor(pipe.transform(x).clip(-5, 5), dtype=torch.float32)
    mean, std = y[train].mean(), y[train].std()
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Invalid training target")
    labels = torch.tensor((y[train] - mean) / std, dtype=torch.float32)
    net = nn.Sequential(
        Block(inputs.shape[1], width, threshold), nn.Dropout(drop),
        Block(width, width // 2, threshold), nn.Dropout(drop),
        nn.Linear(width // 2, 1),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 500, eta_min=0.00002)
    loss = nn.HuberLoss()
    xt = inputs[train]
    for _ in range(300):
        order = torch.randperm(len(train))
        for idx in order.chunk((len(train) + batch - 1) // batch):
            optimizer.zero_grad()
            loss(net(xt[idx]).flatten(), labels[idx]).backward()
            optimizer.step()
        scheduler.step()
    net.eval()
    with torch.no_grad():
        return net(inputs).flatten().numpy() * std + mean
