import pandas as pd
from catboost import CatBoostRanker


def candidate_frame(history, pairs, graph, rate, limit=300):
    seen = history.groupby('user')['item'].agg(set)
    positive = history[history['rating'] == 1]
    blocks = []
    lists = {int(a): group for a, group in pairs.groupby('anchor')}
    for user, group in positive.groupby('user', sort=True):
        anchors = group['item'].to_numpy()
        user_lists = [lists[a] for a in anchors if a in lists]
        if not user_lists:
            continue
        rows = pd.concat(user_lists, ignore_index=True)
        rows = rows[~rows['item'].isin(seen[user])]
        frame = rows.groupby('item').agg(
            relevance=('relevance', 'max'), attraction=('attraction', 'max'),
            rel_sum=('relevance', 'sum'), attr_sum=('attraction', 'sum'),
            support=('anchor', 'size'),
        )
        frame = frame.sort_values(['rel_sum', 'relevance'], ascending=False).head(limit)
        items = frame.index.to_numpy()
        profile = graph[anchors].mean(axis=0)
        frame['user_graph'] = graph[items] @ profile
        frame['item_rate'] = rate[items]
        frame['history_size'] = len(seen[user])
        frame['user'] = user
        blocks.append(frame.reset_index())
    return pd.concat(blocks, ignore_index=True)


class Ranker:
    def __init__(self, depth=4):
        self.model = CatBoostRanker(
            iterations=200, depth=depth, learning_rate=0.05,
            loss_function='YetiRank', random_seed=42, thread_count=4,
            verbose=False, allow_writing_files=False,
        )

    def fit(self, x, y, groups):
        self.model.fit(x, y, group_id=groups)
        return self

    def predict(self, x):
        return self.model.predict(x)
