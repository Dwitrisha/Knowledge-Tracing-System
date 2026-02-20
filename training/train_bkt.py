from models.bkt import BKT
from data.preprocess import load_data, create_sequences

df = load_data("data/student_data.csv")
sequences = create_sequences(df)

bkt = BKT()

for concepts, correctness in sequences[:3]:
    probs = bkt.predict_sequence(correctness)
    print("Mastery progression:", probs)