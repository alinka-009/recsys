import numpy as np
import scipy.sparse as sp
import torch
from sklearn.preprocessing import normalize


class LightGCN:
    def __init__(self, factors=32, layers=2, epochs=5, steps=20, lr=0.03, reg=1e-4, seed=42):
        self.factors = factors
        self.layers = layers
        self.epochs = epochs
        self.steps = steps
        self.lr = lr
        self.reg = reg
        self.seed = seed

    def propagate(self, vectors, graph):
        result = vectors
        for _ in range(self.layers):
            vectors = torch.sparse.mm(graph, vectors)
            result = result + vectors
        return result / (self.layers + 1)

    def fit(self, ui):
        torch.manual_seed(self.seed)
        torch.set_num_threads(4)
        rng = np.random.default_rng(self.seed)
        users, items = ui.shape
        adj = sp.bmat([[None, ui], [ui.T, None]], format='csr')
        degree = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1)
        scale = sp.diags(degree ** -0.5)
        adj = (scale @ adj @ scale).tocoo()
        index = torch.tensor(np.vstack([adj.row, adj.col]), dtype=torch.long)
        graph = torch.sparse_coo_tensor(index, adj.data, adj.shape, check_invariants=True).coalesce()
        vectors = torch.nn.Parameter(torch.randn(users + items, self.factors) * 0.1)
        optimizer = torch.optim.Adam([vectors], lr=self.lr)
        row, col = ui.nonzero()
        for _ in range(self.epochs):
            for _ in range(self.steps):
                take = rng.integers(len(row), size=4096)
                u, pos = row[take], col[take]
                neg = rng.integers(items, size=len(take))
                bad = np.asarray(ui[u, neg]).ravel() > 0
                while bad.any():
                    neg[bad] = rng.integers(items, size=bad.sum())
                    bad = np.asarray(ui[u, neg]).ravel() > 0
                z = self.propagate(vectors, graph)
                diff = (z[u] * (z[users + pos] - z[users + neg])).sum(dim=1)
                nodes = np.concatenate([u, users + pos, users + neg])
                penalty = vectors[nodes].square().sum(dim=1).mean()
                loss = torch.nn.functional.softplus(-diff).mean() + self.reg * penalty
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.item_vecs = self.propagate(vectors, graph).detach().numpy()[users:]
        return self


def build_lists(graph, text, size=100):
    graph = normalize(graph)
    text = normalize(text)
    rows = []
    for start in range(0, len(graph), 256):
        end = min(start + 256, len(graph))
        scores = 0.6 * (graph[start:end] @ graph.T) + 0.4 * (text[start:end] @ text.T)
        scores[np.arange(end - start), np.arange(start, end)] = -np.inf
        top = np.argsort(-scores, axis=1, kind='stable')[:, :size]
        rows.append(top)
    return np.vstack(rows)
