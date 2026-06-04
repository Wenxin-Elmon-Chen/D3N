import torch
import numpy as np

class MIMICDGPAdapter_CF():
    """
    Adapter for the MIMIC-Extract datasets
    """

    def __init__(self, data, cf_seq, Y_max=None, Y_min=None, precompute_a: bool = True):
        self.data = torch.tensor(data, dtype=torch.float64)
        self.cf_seq = cf_seq
        self.T = self.data.shape[1]
        Y_all = self.data[:,:,0]   
        self.Y_max = Y_max if Y_max is not None else Y_all.max()
        self.Y_min = Y_min if Y_min is not None else Y_all.min()
        self._precomputed_a = None
        self._common_a = None

        if precompute_a:
            self.precompute_a()

    def __len__(self):
        return self.data.shape[0]

    def precompute_a(self):
        """
        Precompute the counterfactual treatment sequences `a` for each patient.
        """
        n = self.data.shape[0]

        if not callable(self.cf_seq[0]):
            self._common_a = torch.tensor(self.cf_seq, dtype=torch.double).reshape(-1, 1)
            self._precomputed_a = None
            return

        a_all = torch.zeros((n, len(self.cf_seq), 1), dtype=torch.double)
        for idx in range(n):
            for t in range(len(self.cf_seq)):
                a_all[idx, t] = self.cf_seq[t](
                    self.data[idx : idx + 1, : t + 1, 2:-1],
                    self.data[idx : idx + 1, :t, 0],
                    self.data[idx : idx + 1, :t, 1],
                )

        self._precomputed_a = a_all
        self._common_a = None

    def __getitem__(self, idx):
        L = self.data[idx, :, 2:]
        A = self.data[idx, :, 1].reshape(-1, 1)
        Y = self.data[idx, :, 0].reshape(-1, 1)
        Y = (Y - self.Y_min) / (self.Y_max - self.Y_min + 1e-8)
        W = torch.zeros((1,), dtype=torch.double)

        if self._common_a is not None:
            a = self._common_a
        elif self._precomputed_a is not None:
            a = self._precomputed_a[idx]
        else:
            # Fallback if precompute_a=False
            if callable(self.cf_seq[0]):
                a = torch.zeros(len(self.cf_seq), 1, dtype=torch.double)
                for t in range(len(self.cf_seq)):
                    a[t] = self.cf_seq[t](
                        self.data[idx : idx + 1, : t + 1, 2:-1],
                        self.data[idx : idx + 1, :t, 0],
                        self.data[idx : idx + 1, :t, 1],
                    )
            else:
                a = torch.tensor(self.cf_seq, dtype=torch.double).reshape(-1, 1)

        return {
            "W": W,
            "Y": Y,
            "A": A,
            "L": L,
            "a": a,
        }
