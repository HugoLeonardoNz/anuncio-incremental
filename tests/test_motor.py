"""O motor contra mundos simulados em que a resposta é conhecida."""
import numpy as np
import pytest

from motor import experimento as E
from motor import uplift as U

P = 0.85


def mundo(n: int, semente: int, efeito_real: float = 0.04):
    """Quem navega mais (x0) converte mais e também vê mais anúncio; o anúncio só muda quem tem x1 alto."""
    r = np.random.default_rng(semente)
    x = r.normal(size=(n, 4))
    t = (r.random(n) < P).astype(int)
    viu = ((r.random(n) < 1 / (1 + np.exp(2 - 1.5 * x[:, 0]))) & (t == 1)).astype(int)
    base = 0.02 + 0.10 / (1 + np.exp(1.5 - 1.8 * x[:, 0]))
    ganho = efeito_real * 2 * (x[:, 1] > 0)
    y = (r.random(n) < base + ganho * viu).astype(int)
    return x, t, viu, y, ganho


def test_comparacao_ingenua_erra_e_o_sorteio_acerta():
    _, t, viu, y, ganho = mundo(600_000, 1)
    certo = ganho[viu == 1].mean()
    ingenua = y[viu == 1].mean() - y[viu == 0].mean()
    w = E.por_exposicao(y, t, viu)
    assert ingenua > 1.5 * certo
    assert abs(w.valor - certo) < 3 * w.erro and w.erro < 0.2 * certo


def test_intervalo_de_95_cobre_95_por_cento():
    dentro = 0
    for s in range(300):
        _, t, viu, y, ganho = mundo(20_000, 1000 + s)
        a, b = E.por_exposicao(y, t, viu).intervalo
        dentro += a <= 0.04 <= b
    assert 0.91 <= dentro / 300 <= 0.985


def test_sem_efeito_quase_nunca_acusa_efeito():
    falsos = 0
    for s in range(300):
        _, t, _, y, _ = mundo(20_000, 5000 + s, 0.0)
        falsos += E.diferenca(y[t == 1], y[t == 0]).p < 0.05
    assert falsos / 300 < 0.09


def test_sorteio_quebrado_e_pego():
    assert E.sorteio_integro(850_300, 149_700, P) > 0.05
    assert E.sorteio_integro(840_000, 160_000, P) < 1e-6


def test_controle_exposto_para_a_conta():
    with pytest.raises(ValueError):
        E.por_exposicao(np.array([0, 1, 0, 1]), np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))


def test_amostra_necessaria_entrega_o_poder_prometido():
    n = E.amostra_necessaria(0.05, 0.01, 0.5)
    r = np.random.default_rng(3)
    pegou = np.mean([E.diferenca(r.random(n // 2) < 0.06, r.random(n // 2) < 0.05).p < 0.05 for _ in range(600)])
    assert 0.75 <= pegou <= 0.85


def test_uplift_acha_quem_muda_e_nao_quem_ja_ia_comprar():
    x, t, _, _, _ = mundo(300_000, 9)
    r = np.random.default_rng(10)
    y = (r.random(len(t)) < 0.02 + 0.10 / (1 + np.exp(1.5 - 1.8 * x[:, 0])) + 0.03 * (x[:, 1] > 0) * t).astype(int)
    efeito, chance = U.prever(x, t, y, P)
    muda = x[:, 1] > 0
    topo = lambda o: muda[np.argsort(-o)[: len(o) // 4]].mean()  # noqa: E731
    assert topo(efeito) > 0.85 and topo(chance) < 0.75
    a, lo, _ = U.vantagem(efeito, t, y, P)
    assert lo > 0 and a > U.vantagem(chance, t, y, P)[0]


def test_lista_ao_acaso_nao_ganha_do_acaso():
    _, t, _, y, _ = mundo(300_000, 11)
    _, lo, hi = U.vantagem(np.random.default_rng(2).random(len(y)), t, y, P)
    assert lo < 0 < hi


def test_curva_termina_no_efeito_total():
    _, t, _, y, _ = mundo(300_000, 12)
    fim = U.curva_ganho(np.arange(len(y)), t, y, P, np.array([0.0, 1.0]))
    assert fim[0] == 0 and fim[1] == pytest.approx(E.diferenca(y[t == 1], y[t == 0]).valor, abs=0.002)
