import torch
from torch.utils.data import DataLoader
from models.dkt_lstm import DKT
from data.preprocess import load_data, create_sequences
from data.dkt_dataset import DKTDataset

df = load_data("data/student_data.csv")
sequences = create_sequences(df)

num_concepts = df["concept_id"].nunique()

dataset = DKTDataset(sequences, num_concepts)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

model = DKT(num_concepts)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.BCELoss()

for epoch in range(10):
    total_loss = 0
    for x, y in dataloader:
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss {total_loss}")

torch.save(model.state_dict(), "dkt_model.pth")
print("Model saved.")