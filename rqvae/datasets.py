import pandas as pd
import torch
import torch.utils.data as data
import numpy as np


class EmbDataset(data.Dataset):

    def __init__(self,data_path):

        self.data_path = data_path
        frame = pd.read_parquet(data_path)
        if 'ItemID' in frame:
            expected = np.arange(1, len(frame) + 1)
            observed = frame['ItemID'].to_numpy()
            if not np.array_equal(observed, expected):
                raise ValueError(
                    'Embedding rows must be sorted by ItemID and cover exactly 1..N.'
                )
        self.embeddings = frame['embedding'].values
        self.embeddings = np.stack(self.embeddings, axis=0)
        self.dim = self.embeddings.shape[-1]

    def __getitem__(self, index):
        emb = self.embeddings[index]
        tensor_emb=torch.FloatTensor(emb)
        return tensor_emb

    def __len__(self):
        return len(self.embeddings)
