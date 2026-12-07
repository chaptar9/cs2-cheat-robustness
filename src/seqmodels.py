import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class CNNNet(nn.Module):
    def __init__(self, c=21):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(c, 64, 7, stride=2, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 96, 5, stride=2, padding=2), nn.BatchNorm1d(96), nn.ReLU(),
            nn.Conv1d(96, 128, 5, stride=2, padding=2), nn.BatchNorm1d(128), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x):
        h = self.f(x.transpose(1, 2))
        h = torch.cat([h.max(2).values, h.mean(2)], 1)
        return self.head(h).squeeze(-1)


class AENet(nn.Module):
    def __init__(self, c=21):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(c, 32, 5, 2, 2), nn.ReLU(),
            nn.Conv1d(32, 64, 5, 2, 2), nn.ReLU(),
            nn.Conv1d(64, 16, 5, 2, 2), nn.ReLU())
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(16, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(32, c, 4, 2, 1))

    def forward(self, x):
        return self.dec(self.enc(x.transpose(1, 2))).transpose(1, 2)


class _Base:
    def _stats(self, X):
        n = min(len(X), 10000)
        sub = X[np.random.default_rng(self.seed).choice(len(X), n, replace=False)]
        self.mu = torch.tensor(sub.mean((0, 1)), dtype=torch.float32, device=DEV)
        self.sd = torch.tensor(sub.std((0, 1)) + 1e-6, dtype=torch.float32, device=DEV)

    def _prep(self, xb):
        return (xb.to(DEV) - self.mu) / self.sd


class SeqCNN(_Base):
    def __init__(self, seed=0, epochs=20, bs=512, lr=1e-3, patience=4):
        self.seed, self.epochs, self.bs = seed, epochs, bs
        self.lr, self.patience = lr, patience

    def fit(self, X, y, Xva, yva):
        torch.manual_seed(self.seed)
        self._stats(X)
        self.net = CNNNet(X.shape[2]).to(DEV)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-5)
        pw = torch.tensor((y == 0).sum() / (y == 1).sum(), dtype=torch.float32, device=DEV)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        Xt = torch.from_numpy(X)
        yt = torch.from_numpy(y.astype(np.float32))
        best, bad, state = -1.0, 0, None
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(perm), self.bs):
                b = perm[i:i + self.bs]
                opt.zero_grad()
                loss = lossf(self.net(self._prep(Xt[b])), yt[b].to(DEV))
                loss.backward()
                opt.step()
            ap = average_precision_score(yva, self.score(Xva))
            print(f"    epoch {ep + 1}: val PR-AUC {ap:.3f}", flush=True)
            if ap > best:
                best, bad = ap, 0
                state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(state)
        return self

    @torch.no_grad()
    def score(self, X):
        self.net.eval()
        Xt = torch.from_numpy(np.ascontiguousarray(X))
        out = [self.net(self._prep(Xt[i:i + 2048])).cpu().numpy()
               for i in range(0, len(Xt), 2048)]
        return np.concatenate(out)


class SeqAE(_Base):
    def __init__(self, seed=0, epochs=15, bs=512, lr=1e-3, patience=3):
        self.seed, self.epochs, self.bs = seed, epochs, bs
        self.lr, self.patience = lr, patience

    def fit(self, X, y, Xva, yva):
        torch.manual_seed(self.seed)
        X, Xva = X[y == 0], Xva[yva == 0]
        self._stats(X)
        self.net = AENet(X.shape[2]).to(DEV)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        Xt = torch.from_numpy(X)
        best, bad, state = 1e9, 0, None
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(perm), self.bs):
                xb = self._prep(Xt[perm[i:i + self.bs]])
                opt.zero_grad()
                loss = ((self.net(xb) - xb) ** 2).mean()
                loss.backward()
                opt.step()
            vl = float(self.score(Xva).mean())
            print(f"    epoch {ep + 1}: val recon error {vl:.4f}", flush=True)
            if vl < best:
                best, bad = vl, 0
                state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(state)
        return self

    @torch.no_grad()
    def score(self, X):
        self.net.eval()
        Xt = torch.from_numpy(np.ascontiguousarray(X))
        out = []
        for i in range(0, len(Xt), 2048):
            xb = self._prep(Xt[i:i + 2048])
            out.append(((self.net(xb) - xb) ** 2).mean((1, 2)).cpu().numpy())
        return np.concatenate(out)