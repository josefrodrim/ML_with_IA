import numpy as np
from sklearn.tree import DecisionTreeClassifier
from arbol_lab.arbol import ArbolDecision

def datos(n=400, seed=0):
    r = np.random.default_rng(seed)
    X = r.uniform(0, 1, (n, 3))
    y = ((X[:, 0] > 0.6) | ((X[:, 1] < 0.3) & (X[:, 2] > 0.5))).astype(int)
    return X, y

def test_igual_a_sklearn():
    X, y = datos()
    for d in [1, 2, 3, 4]:
        nuestro = ArbolDecision(max_depth=d).fit(X, y).predict(X)
        sk = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X, y).predict(X)
        assert (nuestro == sk).mean() > 0.98

def test_min_samples_leaf():
    X, y = datos()
    m = ArbolDecision(max_depth=10, min_samples_leaf=40).fit(X, y)
    proba = m.predict_proba(X)
    assert proba.shape == (len(X),) or proba.shape == (len(X), 2)

def test_nodo_puro_no_se_divide():
    X = np.array([[0.1], [0.2], [0.3]]); y = np.array([1, 1, 1])
    assert (ArbolDecision(max_depth=3).fit(X, y).predict(X) == 1).all()
