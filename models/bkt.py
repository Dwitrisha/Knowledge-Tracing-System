class BKT:
    def __init__(self, p_init=0.2, p_learn=0.1, p_guess=0.2, p_slip=0.1):
        self.p_init = p_init
        self.p_learn = p_learn
        self.p_guess = p_guess
        self.p_slip = p_slip

    def update(self, mastery, correct):
        if correct:
            num = mastery * (1 - self.p_slip)
            den = num + (1 - mastery) * self.p_guess
        else:
            num = mastery * self.p_slip
            den = num + (1 - mastery) * (1 - self.p_guess)

        mastery = num / den
        mastery = mastery + (1 - mastery) * self.p_learn
        return mastery

    def predict_sequence(self, correctness_seq):
        mastery = self.p_init
        probs = []

        for correct in correctness_seq:
            mastery = self.update(mastery, correct)
            probs.append(mastery)

        return probs