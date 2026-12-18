# --- cell 1 ---
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def _spectral_embed(A, n_classes):
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float64)
    tau = max(float(deg.mean()), 1e-6)
    inv_sqrt = 1.0 / np.sqrt(deg + tau)
    D_inv = sp.diags(inv_sqrt)
    A_norm = (D_inv @ A.astype(np.float64) @ D_inv).tocsr()

    k = min(max(n_classes + 2, 6), n - 2)
    try:
        vals, vecs = eigsh(A_norm, k=k, which="LM", tol=1e-3, maxiter=500)
    except Exception:
        vals, vecs = eigsh(A_norm, k=max(2, n_classes), which="LA", tol=1e-2, maxiter=300)

    order = np.argsort(-np.abs(vals))
    vals = vals[order]
    vecs = vecs[:, order]

    if len(vals) > n_classes and vals[0] > 0.0:
        v0 = vecs[:, 0]
        if abs(v0.mean()) / (v0.std() + 1e-12) > 2.5:
            vals = vals[1:]
            vecs = vecs[:, 1:]

    scale = np.sqrt(np.maximum(np.abs(vals), 1e-6))
    U = vecs * scale[None, :]
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    U = U / np.maximum(norms, 1e-8)
    return U


def _cv_proba_and_score(Z, train_idx, y_train, n_classes, c_grid=(0.1, 1.0, 10.0)):
    Z_tr = Z[train_idx]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_score = -1.0
    best_c = 1.0

    for c_val in c_grid:
        correct = 0
        total = 0
        for tr_i, va_i in skf.split(Z_tr, y_train):
            clf = LogisticRegression(C=c_val, max_iter=300, solver="lbfgs")
            clf.fit(Z_tr[tr_i], y_train[tr_i])
            preds = clf.predict(Z_tr[va_i])
            correct += int((preds == y_train[va_i]).sum())
            total += len(va_i)
        acc = correct / max(total, 1)
        if acc > best_score:
            best_score = acc
            best_c = c_val

    clf = LogisticRegression(C=best_c, max_iter=400, solver="lbfgs")
    clf.fit(Z_tr, y_train)
    probs = clf.predict_proba(Z)
    return probs, best_score


def predict(A, X, train_idx, y_train, n_classes):
    n = A.shape[0]
    train_idx = np.asarray(train_idx, dtype=np.int64)
    y_train = np.asarray(y_train, dtype=np.int64)

    Xf = np.asarray(X, dtype=np.float64)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xf)

    U = _spectral_embed(A, n_classes)

    p_feat, acc_feat = _cv_proba_and_score(Xs, train_idx, y_train, n_classes, c_grid=(0.05, 0.25, 1.0, 5.0))
    p_spec, acc_spec = _cv_proba_and_score(U, train_idx, y_train, n_classes, c_grid=(0.5, 2.0, 10.0, 50.0))

    chance = 1.0 / n_classes
    w_feat = max(acc_feat - chance, 0.0) ** 2
    w_spec = max(acc_spec - chance, 0.0) ** 2
    w_sum = w_feat + w_spec
    if w_sum < 1e-8:
        w_feat, w_spec = 0.5, 0.5
    else:
        w_feat /= w_sum
        w_spec /= w_sum

    eps = 1e-6
    log_q0 = w_feat * np.log(np.maximum(p_feat, eps)) + w_spec * np.log(np.maximum(p_spec, eps))
    Q = softmax(log_q0, axis=1)

    Y_onehot = np.zeros((n, n_classes), dtype=np.float64)
    Y_onehot[train_idx, y_train] = 1.0
    Q[train_idx] = Y_onehot[train_idx]

    A_f = A.astype(np.float64)
    n_iters = 20
    damp = 0.5
    use_graph = w_spec > 0.08
    use_feat = w_feat > 0.08

    for _ in range(n_iters):
        n_c = Q.sum(axis=0) + 1e-3
        log_post = np.zeros((n, n_classes), dtype=np.float64)

        if use_graph:
            AQ = A_f @ Q
            E = Q.T @ AQ
            E = 0.5 * (E + E.T)
            denom = np.outer(n_c, n_c)
            Omega = (E + 0.5) / (denom + 1.0)
            Omega = np.clip(Omega, 1e-6, 1.0 - 1e-6)
            ll_graph = AQ @ np.log(Omega) - (n_c[None, :] * Omega).sum(axis=0, keepdims=True)
            ll_graph -= ll_graph.mean(axis=1, keepdims=True)
            log_post += ll_graph

        if use_feat:
            mu = (Q.T @ Xs) / n_c[:, None]
            x2 = (Xs ** 2).sum(axis=1, keepdims=True)
            m2 = (mu ** 2).sum(axis=1, keepdims=True).T
            d2 = np.maximum(x2 + m2 - 2.0 * (Xs @ mu.T), 0.0)
            var = float((Q * d2).sum()) / max(n * Xs.shape[1], 1)
            var = max(var, 1e-3)
            ll_feat = -0.5 * d2 / var
            ll_feat -= ll_feat.mean(axis=1, keepdims=True)
            log_post += w_feat * ll_feat

        Q_new = softmax(log_post, axis=1)
        Q_new[train_idx] = Y_onehot[train_idx]
        Q = (1.0 - damp) * Q + damp * Q_new
        Q[train_idx] = Y_onehot[train_idx]

    preds = np.argmax(Q, axis=1).astype(np.int64)
    preds[train_idx] = y_train
    return preds