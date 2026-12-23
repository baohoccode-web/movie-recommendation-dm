"""LightGCN: BPR embeddings averaged over linear propagation on the train graph."""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from movie_rec.data.preparation import TrainBundle
from movie_rec.models._latent import LatentModel


def normalized_adjacency(train: TrainBundle) -> csr_matrix:
    """D^-1/2 A D^-1/2 over users then items; isolated nodes keep zero rows."""
    nodes = sum(train.mapping.shape)
    source, target = train.graph_edges()
    rows, columns = np.concatenate((source, target)), np.concatenate((target, source))
    degree = np.bincount(rows, minlength=nodes)
    values = 1.0 / np.sqrt(degree[rows] * degree[columns])
    return coo_matrix((values, (rows, columns)), shape=(nodes, nodes)).tocsr()


class LightGCN(LatentModel):
    model_id = "lightgcn"

    def __init__(self, layers=2, **params) -> None:
        super().__init__(**params)
        if layers < 0:
            raise ValueError("layers must be nonnegative.")
        self.layers = layers

    def _prepare(self, train: TrainBundle) -> None:
        import torch

        matrix = normalized_adjacency(train).astype(np.float32)
        self._adjacency = torch.sparse_csr_tensor(
            torch.from_numpy(matrix.indptr.astype(np.int64)),
            torch.from_numpy(matrix.indices.astype(np.int64)),
            torch.from_numpy(matrix.data),
            size=matrix.shape,
        ).to(self.device)

    def _propagate(self, embeddings):
        total = layer = embeddings
        for _ in range(self.layers):
            layer = self._adjacency @ layer
            total = total + layer
        return total / (self.layers + 1)
