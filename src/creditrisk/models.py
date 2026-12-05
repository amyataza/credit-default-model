"""The three model families, behind one small interface. All use the same features and the same tuning budget."""
import copy

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn

TRIALS = 20  # the same random-search budget for every family, scored on the validation set only


def sample_params(family: str, rng: np.random.RandomState) -> dict:
    loguni = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    if family == "logistic":
        return {"C": loguni(1e-3, 1e2)}
    if family == "boosting":
        return {"learning_rate": loguni(0.02, 0.3), "max_leaf_nodes": int(rng.randint(8, 64)),
                "min_samples_leaf": int(rng.randint(20, 200)), "l2_regularization": loguni(1e-3, 10)}
    if family == "mlp":
        return {"hidden": int(rng.choice([32, 64, 128, 256])), "layers": int(rng.choice([1, 2, 3])),
                "dropout": float(rng.choice([0.0, 0.1, 0.2, 0.3, 0.4])), "emb_dim": int(rng.choice([2, 4, 8])),
                "lr": loguni(1e-4, 1e-2), "weight_decay": loguni(1e-6, 1e-2)}
    raise ValueError(family)


def fit_logistic(X, y, params):
    return LogisticRegression(C=params["C"], max_iter=3000).fit(X, y)


def fit_boosting(X, y, params):
    return HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                                          random_state=0, **params).fit(X, y)


class Net(nn.Module):
    def __init__(self, cards: list[int], n_num: int, params: dict):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, params["emb_dim"]) for c in cards])
        d = len(cards) * params["emb_dim"] + n_num
        layers = []
        for _ in range(params["layers"]):
            layers += [nn.Linear(d, params["hidden"]), nn.ReLU(), nn.Dropout(params["dropout"])]
            d = params["hidden"]
        layers.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, codes, nums):
        e = [emb(codes[:, j]) for j, emb in enumerate(self.embs)]
        return self.mlp(torch.cat([*e, nums], dim=1)).squeeze(1)


def predict_net(net: Net, codes, nums) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.as_tensor(codes), torch.as_tensor(nums))).numpy()


def fit_mlp(train, val, cards, params, seed: int, max_epochs: int = 60, patience: int = 6, batch: int = 256):
    """Train with AdamW and binary cross-entropy; stop on validation AUC. Returns (best net, best validation AUC)."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    (ctr, ntr, ytr), (cva, nva, yva) = train, val
    net = Net(cards, ntr.shape[1], params)
    opt = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    ctr_t, ntr_t, ytr_t = torch.as_tensor(ctr), torch.as_tensor(ntr), torch.as_tensor(ytr, dtype=torch.float32)
    best, best_state, bad = -1.0, None, 0
    for _ in range(max_epochs):
        net.train()
        order = rng.permutation(len(ytr))
        for i in range(0, len(order), batch):
            b = torch.as_tensor(order[i:i + batch])
            opt.zero_grad()
            loss_fn(net(ctr_t[b], ntr_t[b]), ytr_t[b]).backward()
            opt.step()
        auc = roc_auc_score(yva, predict_net(net, cva, nva))
        if auc > best + 1e-5:
            best, best_state, bad = auc, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net, float(best)
