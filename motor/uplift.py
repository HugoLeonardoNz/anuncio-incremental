"""Em QUEM o anúncio funciona? Efeito previsto por pessoa, sempre fora da amostra.

R-learner (Nie e Wager, 2021) com sorteio conhecido: tira de y o que já ia acontecer e
regride o que sobra no sorteio. Modelo de conversão comum acha quem compra; este acha
quem compra POR CAUSA do anúncio, que é outra lista.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


def _base(semente: int) -> dict:
    return {"max_iter": 120, "learning_rate": 0.06, "max_leaf_nodes": 15, "min_samples_leaf": 400, "l2_regularization": 10.0,
            "early_stopping": False, "random_state": semente}


def prever(x: np.ndarray, t: np.ndarray, y: np.ndarray, e: float, dobras: int = 2, semente: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """(efeito previsto, chance de converter). Cada pessoa é prevista por modelos que nunca a viram."""
    rng = np.random.default_rng(semente)
    d = rng.integers(0, dobras, len(y))
    efeito, chance = np.empty(len(y)), np.empty(len(y))
    for k in range(dobras):
        fora, dentro = np.flatnonzero(d == k), np.flatnonzero(d != k)
        # A previsão de base que entra no resíduo também é cruzada, dentro do treino.
        meia = rng.random(len(dentro)) < 0.5
        m = np.empty(len(dentro))
        for lado in (meia, ~meia):
            m[~lado] = HistGradientBoostingClassifier(**_base(semente)).fit(x[dentro[lado]], y[dentro[lado]]).predict_proba(x[dentro[~lado]])[:, 1]
        rt = t[dentro] - e
        tau = HistGradientBoostingRegressor(**_base(semente)).fit(x[dentro], (y[dentro] - m) / rt, sample_weight=rt ** 2)
        efeito[fora] = tau.predict(x[fora])
        chance[fora] = HistGradientBoostingClassifier(**_base(semente)).fit(x[dentro], y[dentro]).predict_proba(x[fora])[:, 1]
    return efeito, chance


def curva_ganho(ordem: np.ndarray, t: np.ndarray, y: np.ndarray, e: float, cortes: np.ndarray) -> np.ndarray:
    """Conversões a mais por pessoa da base ao anunciar só para a fração do topo da lista (peso inverso do sorteio)."""
    i = np.argsort(-ordem, kind="stable")
    g = np.cumsum(np.where(t[i] == 1, y[i] / e, -y[i] / (1 - e)))
    n = len(y)
    pos = np.clip((cortes * n).astype(int), 0, n)
    return np.where(pos > 0, g[np.maximum(pos, 1) - 1], 0.0) / n


def vantagem(ordem: np.ndarray, t: np.ndarray, y: np.ndarray, e: float, vezes: int = 200, semente: int = 1) -> tuple[float, float, float]:
    """Área entre a curva da lista e a do acaso, com intervalo de 95% por reamostragem de blocos de pessoas."""
    cortes = np.linspace(0, 1, 101)
    rng = np.random.default_rng(semente)
    n, blocos = len(y), 200
    i = np.argsort(-ordem, kind="stable")
    v = np.where(t[i] == 1, y[i] / e, -y[i] / (1 - e))
    faixa, bloco = np.minimum(np.arange(n) * 100 // n, 99), rng.integers(0, blocos, n)
    soma = np.bincount(bloco * 100 + faixa, v, minlength=blocos * 100).reshape(blocos, 100)

    def area(s: np.ndarray) -> float:
        c = np.concatenate([[0], np.cumsum(s)]) / n
        return float(np.trapezoid(c - cortes * c[-1], cortes))

    r = [area(rng.multinomial(blocos, np.full(blocos, 1 / blocos)) @ soma) for _ in range(vezes)]
    return area(soma.sum(0)), *(float(q) for q in np.quantile(r, [0.025, 0.975]))
