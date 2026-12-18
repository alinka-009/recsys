import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def encode(text, factors=64):
    tfidf = TfidfVectorizer(max_features=30000, min_df=2, max_df=0.7, sublinear_tf=True)
    matrix = tfidf.fit_transform(text).astype(np.float32)
    vectors = TruncatedSVD(factors, random_state=42).fit_transform(matrix)
    return matrix, normalize(vectors)


class PairFeatures:
    def __init__(self, ui, observed, graph, text):
        self.graph = normalize(graph)
        self.text = text
        self.likes = np.asarray(ui.sum(axis=0)).ravel()
        self.views = np.asarray(observed.sum(axis=0)).ravel()
        self.rate = (self.likes + 2) / (self.views + 20)
        norm = normalize(ui.T)
        self.cf = (norm @ norm.T).toarray()

    def transform(self, pairs):
        a = pairs['anchor'].to_numpy()
        b = pairs['item'].to_numpy()
        return pd.DataFrame({
            'graph': (self.graph[a] * self.graph[b]).sum(axis=1),
            'text': (self.text[a] * self.text[b]).sum(axis=1),
            'cf': self.cf[a, b],
            'anchor_views': np.log1p(self.views[a]),
            'item_views': np.log1p(self.views[b]),
            'anchor_rate': self.rate[a],
            'item_rate': self.rate[b],
            'pop_ratio': np.log1p(self.views[b]) - np.log1p(self.views[a]),
        })


def label_pairs(pairs, title, vectors):
    a = pairs['anchor'].to_numpy()
    b = pairs['item'].to_numpy()
    lexical = np.asarray(title[a].multiply(title[b]).sum(axis=1)).ravel()
    semantic = (vectors[a] * vectors[b]).sum(axis=1)
    return ((lexical >= 0.15) | ((semantic >= 0.65) & (lexical >= 0.03))).astype(int)
