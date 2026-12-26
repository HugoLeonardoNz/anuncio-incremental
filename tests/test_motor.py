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


def torto(n: int, semente: int, ganho: float = 0.03):
    """Sorteio com defeito: quem navega mais caiu um pouco mais no grupo tratado. O anúncio muda só quem tem x1 alto."""
    r = np.random.default_rng(semente)
    x = r.normal(size=(n, 4))
    t = (r.random(n) < 1 / (1 + np.exp(-1.73 - 0.35 * x[:, 0]))).astype(int)
    base = 0.02 + 0.10 / (1 + np.exp(1.5 - 1.8 * x[:, 0]))
    y = (r.random(n) < base + ganho * (x[:, 1] > 0) * t).astype(int)
    return x, t, y


@pytest.fixture(scope="module")
def previsto():
    x, t, y = torto(400_000, 9)
    return x, t, y, U.estimar(x, t, {"y": y}, ("y",))


def test_sorteio_torto_engana_a_conta_simples_e_o_ajuste_corrige(previsto):
    _, t, y, p = previsto
    simples, ajustado = E.diferenca(y[t == 1], y[t == 0]), U.media(p.nota["y"])
    assert simples.valor - 0.015 > 4 * simples.erro
    assert abs(ajustado.valor - 0.015) < 3 * ajustado.erro


def test_sem_efeito_o_ajuste_da_zero_mesmo_com_sorteio_torto():
    x, t, y = torto(300_000, 21, 0.0)
    assert E.diferenca(y[t == 1], y[t == 0]).p < 1e-6
    assert U.media(U.estimar(x, t, {"y": y}).nota["y"]).p > 0.01


def test_efeito_em_quem_viu_bate_com_o_valor_conhecido():
    x, t, viu, y, ganho = mundo(400_000, 31)
    p = U.estimar(x, t, {"y": y, "viu": viu})
    r = U.razao(p.nota["y"], p.nota["viu"])
    assert abs(r.valor - ganho[viu == 1].mean()) < 3 * r.erro


def test_acha_quem_muda_e_nao_quem_ja_ia_comprar(previsto):
    x, _, _, p = previsto
    muda = x[:, 1] > 0

    def topo(o):
        return muda[np.argsort(-o)[: len(o) // 4]].mean()

    assert topo(p.efeito["y"]) > 0.85 and topo(p.chance["y"]) < 0.75
    assert U.curva_ganho(p.efeito["y"], p.nota["y"])["area"][1] > 0
    assert U.curva_ganho(p.efeito["y"], p.nota["y"], p.chance["y"])["area"][1] > 0


def test_lista_ao_acaso_nao_ganha_do_acaso_e_a_curva_fecha_no_total(previsto):
    nota = previsto[3].nota["y"]
    c = U.curva_ganho(np.random.default_rng(2).random(len(nota)), nota)
    assert c["area"][1] < 0 < c["area"][2]
    assert c["ganho"][0] == 0 and c["ganho"][-1] == pytest.approx(nota.mean())


def test_arquivo_em_ordem_nao_engana_quando_o_treino_e_so_uma_parte():
    """Já aconteceu: treinar com as primeiras linhas de um arquivo ordenado enviesou o ajuste."""
    x, t, y = torto(400_000, 41)
    i = np.argsort(x[:, 0])
    p = U.estimar(x[i], t[i], {"y": y[i]}, teto=40_000)
    e = U.media(p.nota["y"])
    assert abs(e.valor - 0.015) < 3 * e.erro
