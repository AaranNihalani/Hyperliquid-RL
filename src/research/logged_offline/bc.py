"""Behaviour-cloning baseline: MSE regression of the logged action (A1, A2 in [0,1]) on the same state, same 4x64 swish MLP.
python -m src.research.logged_offline.bc --data <train.npz> --scales tight25_p95 --out experiments/logged_offline/runs/bc_tight25 [--emb]"""
import argparse, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from src.research.logged_offline import data as Dd
from src.research.logged_offline.scales import load_scales


def make_net(d):
    L = []; k = d
    for _ in range(4): L += [nn.Linear(k, 64), nn.SiLU()]; k = 64
    return nn.Sequential(*L, nn.Linear(k, 2), nn.Sigmoid())


class BCPolicy:
    def __init__(self, path, device='cuda:0'):
        z = torch.load(path, map_location=device); self.mu, self.sd = z['mu'].to(device), z['sd'].to(device)
        self.net = make_net(len(self.mu)).to(device); self.net.load_state_dict(z['net']); self.dev = device
    def predict(self, obs):
        with torch.no_grad():
            x = (torch.as_tensor(obs, dtype=torch.float32, device=self.dev) - self.mu) / self.sd
            return self.net(x.clamp(-10, 10)).cpu().numpy()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--scales', required=True); p.add_argument('--out', required=True)
    p.add_argument('--emb', action='store_true'); p.add_argument('--epochs', type=int, default=8); p.add_argument('--device', default='cuda:0'); a = p.parse_args()
    D = Dd.load(a.data, load_scales(a.scales), emb=a.emb); r = D['real'] > 0
    X = torch.as_tensor(D['obs'][r]); Y = torch.as_tensor(D['act'][r])
    mu = X.mean(0); sd = X.std(0).clamp_min(1e-3); X = ((X - mu) / sd).clamp(-10, 10).to(a.device); Y = Y.to(a.device)
    net = make_net(X.shape[1]).to(a.device); opt = torch.optim.Adam(net.parameters(), 3e-4)
    n = len(X); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        perm = torch.randperm(n, device=a.device); tot = 0
        for i in range(0, n, 1024):
            b = perm[i:i + 1024]; loss = ((net(X[b]) - Y[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        print(f'epoch {ep} mse {tot / n:.5f}', flush=True)
    torch.save(dict(net=net.state_dict(), mu=mu.cpu(), sd=sd.cpu()), out / 'bc.pt')
    json.dump(dict(args=vars(a), n=int(n)), open(out / 'meta.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
