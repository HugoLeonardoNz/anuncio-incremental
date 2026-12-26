"""O anúncio causou alguma coisa? Contas do experimento, a partir de contagens.

Três perguntas diferentes que relatório de mídia costuma misturar:
  ingênua   quem VIU o anúncio converte mais do que quem não viu? (viés: quem vê já navegava mais)
  oferta    quem foi SORTEADO para receber converte mais do que quem não foi? (efeito causal da campanha)
  exposição quanto o anúncio muda quem de fato o vê? (oferta ÷ parte que viu, estimador de Wald)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, norm

Z95 = float(norm.ppf(0.975))


@dataclass(frozen=True)
class Efeito:
    valor: float
    erro: float

    @property
    def intervalo(self) -> tuple[float, float]:
        return self.valor - Z95 * self.erro, self.valor + Z95 * self.erro

    @property
    def p(self) -> float:
        return float(2 * norm.sf(abs(self.valor / self.erro)))


def sorteio_integro(tratados: int, controle: int, esperado: float) -> float:
    """p-valor de a divisão dos grupos ter saído do sorteio planejado. Perto de zero, o experimento está quebrado."""
    n = tratados + controle
    e = np.array([n * esperado, n * (1 - esperado)])
    return float(chi2.sf((((np.array([tratados, controle]) - e) ** 2) / e).sum(), 1))


def desequilibrio(xt: np.ndarray, xc: np.ndarray) -> np.ndarray:
    """Diferença de médias em desvios padrão, por coluna. Acima de 0,1 os grupos não eram iguais antes do anúncio."""
    dp = np.sqrt((xt.var(0) + xc.var(0)) / 2)
    return (xt.mean(0) - xc.mean(0)) / np.where(dp > 0, dp, 1)


def diferenca(y1: np.ndarray, y0: np.ndarray) -> Efeito:
    return Efeito(float(y1.mean() - y0.mean()), float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))))


def por_exposicao(y: np.ndarray, t: np.ndarray, viu: np.ndarray) -> Efeito:
    """Wald: efeito da oferta dividido pela diferença de exposição; erro pelo resíduo do sorteio como instrumento."""
    if viu[t == 0].any():
        raise ValueError("há gente do controle que viu o anúncio: a leitura 'só o tratado pode ver' não vale")
    prim = viu[t == 1].mean()
    if prim == 0:
        raise ValueError("ninguém foi exposto")
    ef = (y[t == 1].mean() - y[t == 0].mean()) / prim
    r = y - ef * viu
    erro = np.sqrt(r[t == 1].var(ddof=1) / (t == 1).sum() + r[t == 0].var(ddof=1) / (t == 0).sum()) / prim
    return Efeito(float(ef), float(erro))


def amostra_necessaria(base: float, ganho: float, parte_tratada: float, poder: float = 0.8) -> int:
    """Pessoas no total para enxergar um ganho absoluto `ganho` sobre a taxa `base`."""
    q = base + ganho
    v = q * (1 - q) / parte_tratada + base * (1 - base) / (1 - parte_tratada)
    return int(np.ceil((Z95 + norm.ppf(poder)) ** 2 * v / ganho ** 2))
