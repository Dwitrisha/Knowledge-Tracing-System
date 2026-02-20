import torch
from torch.utils.data import Dataset

class DKTDataset(Dataset):
    def __init__(self, sequences, num_concepts):
        self.sequences = sequences
        self.num_concepts = num_concepts

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        concepts, correctness = self.sequences[idx]
        seq_len = len(concepts)

        x = torch.zeros(seq_len, self.num_concepts * 2)
        y = torch.zeros(seq_len, self.num_concepts)

        for t in range(seq_len - 1):
            concept = concepts[t]
            correct = correctness[t]

            if correct:
                x[t, concept + self.num_concepts] = 1
            else:
                x[t, concept] = 1

            y[t, concepts[t + 1]] = correctness[t + 1]

        return x, y