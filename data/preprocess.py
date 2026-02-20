import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    df = df.sort_values(["student_id", "timestamp"])
    return df

def create_sequences(df):
    sequences = []
    grouped = df.groupby("student_id")

    for student, data in grouped:
        concepts = data["concept_id"].values
        correctness = data["correct"].values
        sequences.append((concepts, correctness))

    return sequences