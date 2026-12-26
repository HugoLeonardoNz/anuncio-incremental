"""Notas → JSON do painel. Todo número da página sai daqui."""
from __future__ import annotations

import json
import os

import duckdb
import numpy as np

from motor import experimento as E
from motor import uplift as U

from . import config as C


def efeito(e: E.Efeito) -> dict:
    a, b = e.intervalo
    return {"valor": e.valor, "min": a, "max": b}


def grupos(ordem: np.ndarray, nota: np.ndarray, y: np.ndarray, t: np.ndarray) -> dict:
    """Dez grupos iguais, do maior ao menor efeito previsto: o que o modelo prometeu e o que aconteceu."""
    solto = np.random.default_rng(3).permutation(len(nota))
    partes = np.array_split(solto[np.argsort(-ordem[solto], kind="stable")], 10)
    real = [efeito(U.media(nota[i])) for i in partes]
    return {"previsto": [float(ordem[i].mean()) for i in partes], "real": [r["valor"] for r in real], "min": [r["min"] for r in real],
            "max": [r["max"] for r in real], "sem_anuncio": [float(y[i][t[i] == 0].mean()) for i in partes]}


def publicar() -> None:
    con = duckdb.connect(config={"memory_limit": "3GB"})
    d = con.execute(f"SELECT * FROM read_parquet('{C.BRONZE.as_posix()}') ORDER BY linha").fetchnumpy()  # noqa: S608 caminho fixo
    q = con.execute(f"SELECT * FROM read_parquet('{C.NOTAS.as_posix()}') ORDER BY linha").fetchnumpy()  # noqa: S608 caminho fixo
    if not np.array_equal(d["linha"], q["linha"]):
        raise RuntimeError("notas e bronze não falam das mesmas pessoas; rode modelar de novo")
    t, viu, e = d["treatment"], d["exposure"], q["sorteio"]
    n = len(t)
    peso = np.where(t == 1, 1 / e, 1 / (1 - e))

    def desequilibrio(x):
        dp = x.std()
        w = [np.average(x[t == g], weights=peso[t == g]) for g in (1, 0)]
        return float((x[t == 1].mean() - x[t == 0].mean()) / dp), float((w[0] - w[1]) / dp)

    des = [desequilibrio(d[c]) for c in C.X]
    pior = max(abs(b) for _, b in des)
    if pior > C.DESIGUAL:
        raise RuntimeError(f"os grupos continuam desiguais depois do ajuste ({pior:.4f} desvio); o efeito não é confiável")
    saida = {
        "base": {"pessoas": n, "tratados": int(t.sum()), "controle": int(n - t.sum()), "viram": int(viu.sum()),
                 "visitas": int(d["visit"].sum()), "conversoes": int(d["conversion"].sum())},
        "sorteio": {"coluna": C.X, "antes": [a for a, _ in des], "depois": [b for _, b in des], "acaso": float(E.Z95 * np.sqrt(1 / t.sum() + 1 / (n - t.sum())))},
    }
    for nome, coluna in C.ALVOS.items():
        y = d[coluna].astype(float)
        nota = q[f"nota_{nome}"]
        quem_viu = U.razao(nota, q["nota_viu"])
        creditadas = int(y[viu == 1].sum())
        listas = {k: U.curva_ganho(q[f"{k}_{nome}"], nota) for k in ("efeito", "chance")}
        saida[nome] = {
            "taxa": {"viu": float(y[viu == 1].mean()), "nao_viu": float(y[viu == 0].mean()), "controle": float(y[t == 0].mean()), "tratado": float(y[t == 1].mean())},
            "oferta": {"simples": efeito(E.diferenca(y[t == 1], y[t == 0])), "ajustado": efeito(U.media(nota))},
            "quem_viu": {"ingenuo": efeito(E.diferenca(y[viu == 1], y[viu == 0])), "simples": efeito(E.por_exposicao(y, t, viu)), "ajustado": efeito(quem_viu)},
            "creditadas": creditadas,
            "causadas": {k: v * int(viu.sum()) for k, v in efeito(quem_viu).items()},
            "listas": {k: {"ganho": c["ganho"].tolist(), "min": c["min"].tolist(), "max": c["max"].tolist(), "area": c["area"]} for k, c in listas.items()},
            "efeito_contra_chance": U.curva_ganho(q[f"efeito_{nome}"], nota, q[f"chance_{nome}"])["area"],
            "grupos": grupos(q[f"efeito_{nome}"], nota, y, t),
        }
    arredondado = json.loads(json.dumps(saida), parse_float=lambda s: float(f"{float(s):.6g}"))
    tmp = C.SAIDA.with_suffix(".tmp")
    tmp.write_text(json.dumps(arredondado, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, C.SAIDA)
