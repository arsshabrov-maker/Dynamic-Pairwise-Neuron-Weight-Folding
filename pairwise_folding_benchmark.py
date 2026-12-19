import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'=== RANDOM PAIRWISE NEURON & WEIGHT FOLDING BENCHMARK | {device} ===')

def make_scan_data(n_train: int = 2400, n_test: int = 600, seed: int = 42):
    rng = np.random.RandomState(seed)

    def gen(is_test):
        if is_test:
            a, t, m, c = 2, rng.randint(3, 5), rng.randint(1, 3), rng.randint(0, 2)
        else:
            if rng.rand() < 0.75:
                a, t, m, c = rng.randint(0, 2), rng.randint(3, 5), rng.randint(0, 3), rng.randint(0, 2)
            else:
                a, t, m, c = 2, rng.randint(3, 5), 0, 0
        toks = [a, t, 5 + m if m > 0 else 0, 7 if c else 0]
        v = np.zeros(32, dtype=np.float32)
        for i, tk in enumerate(toks):
            v[i * 8 + tk] = 1.0
        return v, (a * 4 + (t - 3) * 2 + (m + c) % 2) % 12

    X_tr, y_tr = zip(*[gen(False) for _ in range(n_train)])
    X_te, y_te = zip(*[gen(True) for _ in range(n_test)])
    return (
        torch.tensor(np.array(X_tr), device=device),
        torch.tensor(np.array(y_tr), dtype=torch.long, device=device),
        torch.tensor(np.array(X_te), device=device),
        torch.tensor(np.array(y_te), dtype=torch.long, device=device),
        32,
        12,
    )

def make_maze_15x15(n_samples: int = 2000, seed: int = 42):
    rng = np.random.RandomState(seed)
    G = 15
    X_list, y_list = [], []
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    while len(X_list) < n_samples:
        grid = (rng.rand(G, G) < 0.28).astype(np.float32)
        sr, sc = rng.randint(0, G), rng.randint(0, G)
        gr, gc = rng.randint(0, G), rng.randint(0, G)
        if abs(sr - gr) + abs(sc - gc) < 8:
            continue
        grid[sr, sc], grid[gr, gc] = 0.0, 0.0
        dist = np.full((G, G), 999, dtype=np.int32)
        dist[gr, gc] = 0
        q = [(gr, gc)]
        for r, c in q:
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < G and 0 <= nc < G and grid[nr, nc] == 0.0 and dist[nr, nc] > dist[r, c] + 1:
                    dist[nr, nc] = dist[r, c] + 1
                    q.append((nr, nc))
        if 10 <= dist[sr, sc] < 999:
            best_d, best_dir = dist[sr, sc], -1
            for d_idx, (dr, dc) in enumerate(dirs):
                nr, nc = sr + dr, sc + dc
                if 0 <= nr < G and 0 <= nc < G and dist[nr, nc] < best_d:
                    best_d, best_dir = dist[nr, nc], d_idx
            if best_dir != -1:
                pos = np.zeros((G, G), dtype=np.float32)
                pos[sr, sc], pos[gr, gc] = 1.0, -1.0
                X_list.append(np.concatenate([grid.flatten(), pos.flatten()]))
                y_list.append(best_dir)
    X = torch.tensor(np.array(X_list), device=device)
    y = torch.tensor(np.array(y_list), dtype=torch.long, device=device)
    sp = int(0.8 * n_samples)
    return X[:sp], y[:sp], X[sp:], y[sp:], G * G * 2, 4

class PairwiseFoldingMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hid: int = 80, fold_ratio: float = 0.2):
        super().__init__()
        self.hid = hid
        self.fold_ratio = fold_ratio
        self.fc1 = nn.Linear(in_dim, hid)
        self.fc2 = nn.Linear(hid, hid)
        self.fc3 = nn.Linear(hid, out_dim)

    def _fold_layer_and_next_weights(self, h: torch.Tensor, next_linear: nn.Linear) -> torch.Tensor:
        if not self.training or self.fold_ratio <= 0.0:
            return next_linear(h)

        n_pairs = int((self.hid * self.fold_ratio) // 2)
        if n_pairs == 0:
            return next_linear(h)

        perm = torch.randperm(self.hid, device=h.device)
        idx_a = perm[:n_pairs]
        idx_b = perm[n_pairs : 2 * n_pairs]
        idx_rest = perm[2 * n_pairs :]

        scale = 0.70710678  # 1 / sqrt(2) for variance preservation
        h_paired = (h[:, idx_a] + h[:, idx_b]) * scale
        h_new = torch.cat([h_paired, h[:, idx_rest]], dim=1)

        W = next_linear.weight
        W_paired = (W[:, idx_a] + W[:, idx_b]) * scale
        W_new = torch.cat([W_paired, W[:, idx_rest]], dim=1)

        return F.linear(h_new, W_new, next_linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.gelu(self.fc1(x))
        h2 = F.gelu(self._fold_layer_and_next_weights(h1, self.fc2))
        return self._fold_layer_and_next_weights(h2, self.fc3)

class StandardDropoutMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hid: int = 80, drop_p: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.GELU(), nn.Dropout(drop_p),
            nn.Linear(hid, hid), nn.GELU(), nn.Dropout(drop_p),
            nn.Linear(hid, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

if __name__ == '__main__':
    TASKS = [
        ('BENCHMARK 1: FULL SCAN (Symbolic Logic)', make_scan_data, 64, 35),
        ('BENCHMARK 2: Maze 15x15 (Pathfinding)', make_maze_15x15, 96, 30),
    ]
    SEEDS = (42, 123, 2026)

    for t_name, data_fn, hid, epochs in TASKS:
        print('\n' + '=' * 88)
        print(t_name)
        print('-' * 88)
        _, _, _, _, in_d, out_d = data_fn(seed=42)
        configs = [
            ('0. Standard MLP (0% Folding)', lambda: PairwiseFoldingMLP(in_d, out_d, hid=hid, fold_ratio=0.0)),
            ('1. Classic Dropout (20% Drop)', lambda: StandardDropoutMLP(in_d, out_d, hid=hid, drop_p=0.20)),
            ('2. Pairwise Folding (10% Merged — Ours)', lambda: PairwiseFoldingMLP(in_d, out_d, hid=hid, fold_ratio=0.10)),
            ('3. Pairwise Folding (20% Merged — Ours)', lambda: PairwiseFoldingMLP(in_d, out_d, hid=hid, fold_ratio=0.20)),
            ('4. Pairwise Folding (50% Merged — Ours)', lambda: PairwiseFoldingMLP(in_d, out_d, hid=hid, fold_ratio=0.50)),
        ]
        res = {lb: [] for lb, _ in configs}

        for sd in SEEDS:
            X_tr, y_tr, X_te, y_te, _, _ = data_fn(seed=sd)
            for lb, fn in configs:
                torch.manual_seed(sd)
                net = fn().to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=1e-4)
                best = 0.0
                for _ in range(epochs):
                    net.train()
                    perm = torch.randperm(len(X_tr), device=device)
                    for b in range(0, len(X_tr), 128):
                        idx = perm[b : b + 128]
                        opt.zero_grad()
                        F.cross_entropy(net(X_tr[idx]), y_tr[idx]).backward()
                        opt.step()
                    net.eval()
                    with torch.no_grad():
                        best = max(best, (net(X_te).argmax(1) == y_te).float().mean().item() * 100.0)
                res[lb].append(best)

        for lb, _ in configs:
            print(f"{lb:<44} | Test Acc: {np.mean(res[lb]):5.2f}% ± {np.std(res[lb]):4.2f}%")
    print('=' * 88)
