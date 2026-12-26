"""Efeito ajustado e efeito por pessoa, sempre fora da amostra.

Por que ajustar um experimento sorteado? Porque o sorteio publicado não é limpo: as características
preveem (pouco) quem foi tratado. Com isso, tratado menos controle mistura efeito com diferença de público.

  nota     AIPW (Robins e Rotnitzky): a média dela é o efeito médio já corrigido, com erro padrão direto
  efeito   R-learner (Nie e Wager, 2021): em quem o anúncio muda o resultado
  chance   probabilidade de converter: acha quem compra, que é outra lista

Cada metade é avaliada por modelos treinados só na outra. Dentro do treino, uma parte aprende os modelos de
apoio e a outra aprende o efeito, para o efeito não decorar o erro do apoio.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .experimento import Efeito

LIMITE = 0.02  # nenhuma pessoa pesa mais que 1/0,02


@dataclass
class Previsao:
    nota: dict[str, np.ndarray]
    efeito: dict[str, np.ndarray]
    chance: dict[str, np.ndarray]
    sorteio: np.ndarray


def _arvores(classe, semente: int):
    return classe(max_iter=100, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=400, l2_regularization=10.0,
                  early_stopping=False, random_state=semente)


def _chance(x, y, semente):
    """Modelo de probabilidade; com uma classe só (controle nunca vê o anúncio) devolve a constante."""
    if y.min() == y.max():
        return lambda z: np.full(len(z), float(y[0]))
    m = _arvores(HistGradientBoostingClassifier, semente).fit(x, y)
    return lambda z: m.predict_proba(z)[:, 1]


def estimar(x: np.ndarray, t: np.ndarray, alvos: dict[str, np.ndarray], com_efeito: tuple[str, ...] = (),
            teto: int = 2_000_000, semente: int = 7, avisar=lambda _: None) -> Previsao:
    rng = np.random.default_rng(semente)
    n = len(t)
    parte = rng.integers(0, 4, n)  # 0 e 1: metade A; 2 e 3: metade B
    p = Previsao({k: np.empty(n) for k in alvos}, {k: np.empty(n) for k in com_efeito}, {k: np.empty(n) for k in com_efeito}, np.empty(n))
    for apoio, resto, fora in ((2, 3, (0, 1)), (0, 1, (2, 3))):
        # Sorteada, nunca as primeiras: o arquivo da Criteo é uma colagem de testes, um trecho depois do outro.
        a, b = (rng.permutation(np.flatnonzero(parte == q))[:teto] for q in (apoio, resto))
        f = np.flatnonzero(np.isin(parte, fora))
        xa, xb, xf = x[a], x[b], x[f]
        fe = _chance(xa, t[a], semente)
        e = np.clip(fe(xf), LIMITE, 1 - LIMITE)
        eb = np.clip(fe(xb), LIMITE, 1 - LIMITE) if com_efeito else None
        p.sorteio[f] = e
        for nome, y in alvos.items():
            f1, f0 = (_chance(xa[t[a] == g], y[a][t[a] == g], semente) for g in (1, 0))
            m1, m0 = f1(xf), f0(xf)
            p.nota[nome][f] = m1 - m0 + t[f] * (y[f] - m1) / e - (1 - t[f]) * (y[f] - m0) / (1 - e)
            if nome in com_efeito:
                p.chance[nome][f] = e * m1 + (1 - e) * m0
                rt = t[b] - eb
                mb = eb * f1(xb) + (1 - eb) * f0(xb)
                p.efeito[nome][f] = _arvores(HistGradientBoostingRegressor, semente).fit(xb, (y[b] - mb) / rt, sample_weight=rt ** 2).predict(xf)
            avisar(f"metade {fora}: {nome}")
    return p


def media(nota: np.ndarray) -> Efeito:
    return Efeito(float(nota.mean()), float(nota.std(ddof=1) / np.sqrt(len(nota))))


def razao(nota_y: np.ndarray, nota_viu: np.ndarray) -> Efeito:
    """Efeito em quem viu o anúncio: efeito da oferta dividido pelo quanto a oferta aumenta a exposição."""
    v = nota_y.mean() / nota_viu.mean()
    r = (nota_y - v * nota_viu) / nota_viu.mean()
    return Efeito(float(v), float(r.std(ddof=1) / np.sqrt(len(r))))


def _faixas(ordem, nota, blocos, semente):
    n = len(nota)
    # Muita gente empata; o desempate é sorteado, para a lista não herdar a ordem do arquivo.
    solto = np.random.default_rng(semente + 2).permutation(n)
    i = solto[np.argsort(-ordem[solto], kind="stable")]
    bloco = np.random.default_rng(semente).integers(0, blocos, n)[i]  # sorteado por pessoa: mesma semente, mesmo bloco em toda lista
    faixa = np.minimum(np.arange(n) * 100 // n, 99)
    return np.bincount(bloco * 100 + faixa, nota[i], minlength=blocos * 100).reshape(blocos, 100) / n


def curva_ganho(ordem: np.ndarray, nota: np.ndarray, contra: np.ndarray | None = None, vezes: int = 1000, blocos: int = 400, semente: int = 1) -> dict:
    """Conversões a mais por pessoa da base ao anunciar só para o topo da lista, de 0 a 100%.

    `area` é o ganho médio sobre escolher ao acaso (ou sobre a lista `contra`), com 95% por reamostragem de pessoas.
    """
    cortes = np.linspace(0, 1, 101)

    def acumula(s):
        return np.concatenate([np.zeros((*s.shape[:-1], 1)), np.cumsum(s, -1)], -1)

    s = _faixas(ordem, nota, blocos, semente)
    o = None if contra is None else _faixas(contra, nota, blocos, semente)
    pesos = np.random.default_rng(semente + 1).multinomial(blocos, np.full(blocos, 1 / blocos), vezes)
    c, cb = acumula(s.sum(0)), acumula(pesos @ s)
    r, rb = (c[-1] * cortes, cb[:, -1:] * cortes) if o is None else (acumula(o.sum(0)), acumula(pesos @ o))
    lo, hi = np.quantile(cb, [0.025, 0.975], axis=0)
    alo, ahi = np.quantile(np.trapezoid(cb - rb, cortes, axis=-1), [0.025, 0.975])
    return {"ganho": c, "min": lo, "max": hi, "area": (float(np.trapezoid(c - r, cortes)), float(alo), float(ahi))}
