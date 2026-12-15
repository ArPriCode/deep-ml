# --- cell 1 ---
import numpy as np
from sklearn.linear_model import LogisticRegression

def train(X_train, y_train, X_val, y_val):
    best_model = None
    best_acc = -1.0

    for c in [0.01, 0.1, 1.0, 10.0]:
        model = LogisticRegression(C=c, max_iter=1000, random_state=42)
        model.fit(X_train, y_train)
        acc = model.score(X_val, y_val)
        if acc > best_acc:
            best_acc = acc
            best_model = model

    def predict(X):
        return best_model.predict(X)

    return predict