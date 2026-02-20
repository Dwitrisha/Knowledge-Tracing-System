import torch
import torch.nn as nn

class DKT(nn.Module):
    def __init__(self, num_concepts, hidden_size=100):
        super(DKT, self).__init__()
        self.input_size = num_concepts * 2

        self.lstm = nn.LSTM(self.input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_concepts)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out)
        return self.sigmoid(out)