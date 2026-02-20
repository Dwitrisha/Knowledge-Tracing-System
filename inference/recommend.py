def recommend_next(mastery_probs):
    sorted_concepts = sorted(mastery_probs.items(), key=lambda x: x[1])
    return sorted_concepts[0][0]