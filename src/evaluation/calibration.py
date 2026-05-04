import torch
import torch.nn.functional as F


def fit_temperature(logits, labels, max_iter=50):
    """LBFGS on log_T to minimize CE of logits/T against labels. Returns T clipped to [1, 10]."""
    log_T = torch.zeros(1, requires_grad=True, device=logits.device)
    opt = torch.optim.LBFGS([log_T], max_iter=max_iter, lr=0.1)

    def closure():
        opt.zero_grad()
        T = log_T.exp()
        loss = F.cross_entropy(logits / T, labels)
        loss.backward()
        return loss

    opt.step(closure)
    T = log_T.exp().item()
    return float(min(max(T, 1.0), 10.0))


def compute_nll(logits, labels):
    return F.cross_entropy(logits, labels).item()


def compute_ece(logits, labels, n_bins=15):
    probs = F.softmax(logits, dim=-1)
    conf, pred = probs.max(dim=-1)
    correct = (pred == labels).float()
    bin_edges = torch.linspace(0, 1, n_bins + 1, device=logits.device)
    ece = torch.zeros(1, device=logits.device)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if in_bin.any():
            acc = correct[in_bin].mean()
            mc = conf[in_bin].mean()
            ece += (in_bin.float().mean() * (acc - mc).abs())
    return ece.item()


def linear_cka(X, Y):
    """Linear CKA (Kornblith et al. 2019). X, Y: (n, d) float tensors."""
    X = X.float()
    Y = Y.float()
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    num = (X.T @ Y).pow(2).sum()
    den = (X.T @ X).norm() * (Y.T @ Y).norm()
    return float((num / (den + 1e-12)).item())
