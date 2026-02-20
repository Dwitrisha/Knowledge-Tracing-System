import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_data(num_students=200, num_concepts=5, interactions=40):
    rows = []

    for student in range(num_students):
        mastery = np.random.rand(num_concepts) * 0.3
        time = datetime.now()

        for i in range(interactions):
            concept = random.randint(0, num_concepts - 1)

            prob_correct = mastery[concept]
            correct = np.random.rand() < prob_correct

            if correct:
                mastery[concept] += 0.05
                mastery[concept] = min(mastery[concept], 1.0)

            rows.append([
                student,
                concept,
                int(correct),
                time + timedelta(minutes=i)
            ])

    df = pd.DataFrame(rows, columns=["student_id", "concept_id", "correct", "timestamp"])
    df.to_csv("data/student_data.csv", index=False)

if __name__ == "__main__":
    generate_data()
    print("Dataset generated.")