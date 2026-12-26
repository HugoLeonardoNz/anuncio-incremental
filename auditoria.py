"""Refaz os números publicados por outro caminho e compara.

    python auditoria.py

Não usa motor/ nem pipeline/. As contagens saem de SQL na bronze. O efeito ajustado, que no pipeline vem de
árvores, aqui vem de regressão linear por faixas em cada grupo (Lin, 2013): outro método, mesma pergunta.
Sai com código 1 se algo não bater.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import duckdb
import numpy as np

RAIZ = Path(__file__).resolve().parent
PUB = json.loads((RAIZ / "saida" / "anuncio.json").read_text(encoding="utf-8"))
BRONZE, NOTAS = ((RAIZ / "data" / f"{n}.parquet").as_posix() for n in ("bronze", "notas"))
RES: list[dict] = []


def confere(item: str, publicado: float, refeito: float, folga: float = 0.0) -> None:
    ok = abs(publicado - refeito) <= folga + 1e-9
    RES.append({"item": item, "publicado": publicado, "refeito": float(f"{float(refeito):.10g}"), "folga": folga, "ok": bool(ok)})


def meia(e: dict) -> float:
    return (e["max"] - e["min"]) / 2


def faixas(x: np.ndarray, k: int = 12) -> np.ndarray:
    """Uma coluna 0/1 por faixa de valor, mais o próprio valor: reta e degraus juntos."""
    b = np.searchsorted(np.unique(np.quantile(x[::50], np.linspace(0, 1, k + 1)[1:-1])), x)
    return np.column_stack([(b == j).astype("f4") for j in range(1, b.max() + 1)] + [((x - x.mean()) / x.std()).astype("f4")])


def regressao(m: np.ndarray, t: np.ndarray, alvos: np.ndarray) -> np.ndarray:
    """Média prevista se todos fossem tratados menos a prevista se ninguém fosse, por alvo."""
    c = []
    for g in (1, 0):
        a, xtx, xty = t == g, 0.0, 0.0
        for p in np.array_split(np.flatnonzero(a), 24):
            z = m[p].astype("f8")
            xtx, xty = xtx + z.T @ z, xty + z.T @ alvos[p]
        c.append(np.linalg.lstsq(xtx, xty, rcond=1e-10)[0])
    return m.mean(0, dtype="f8") @ (c[0] - c[1])


def main() -> int:
    con = duckdb.connect(config={"memory_limit": "3GB"})
    con.execute(f"CREATE VIEW b AS SELECT * FROM read_parquet('{BRONZE}')")  # noqa: S608 caminho fixo
    base = PUB["base"]
    r = con.execute("SELECT count(*), sum(treatment), sum(1 - treatment), sum(exposure), sum(visit), sum(conversion) FROM b").fetchone()
    for k, v in zip(("pessoas", "tratados", "controle", "viram", "visitas", "conversoes"), r):
        confere(f"contagem: {k}", base[k], v)
    colunas = {"visita": "visit", "conversao": "conversion"}
    for nome, c in colunas.items():
        p = PUB[nome]
        viu, nao, ctrl, trat, cred = con.execute(
            f"SELECT avg({c}) FILTER (exposure = 1), avg({c}) FILTER (exposure = 0), avg({c}) FILTER (treatment = 0), avg({c}) FILTER (treatment = 1), "  # noqa: S608 coluna fixa
            f"sum({c}) FILTER (exposure = 1) FROM b").fetchone()
        for k, v in (("viu", viu), ("nao_viu", nao), ("controle", ctrl), ("tratado", trat)):
            confere(f"{nome}: taxa de {k}", p["taxa"][k], v, 1e-6)
        confere(f"{nome}: creditadas ao anúncio", p["creditadas"], cred)
        confere(f"{nome}: efeito pela conta simples", p["oferta"]["simples"]["valor"], trat - ctrl, 1e-6)
        confere(f"{nome}: efeito em quem viu, conta simples", p["quem_viu"]["simples"]["valor"], (trat - ctrl) / (base["viram"] / base["tratados"]), 1e-5)

    d = con.execute("SELECT * FROM b ORDER BY linha").fetchnumpy()
    t = d["treatment"]
    y = np.column_stack([d["visit"], d["conversion"], d["exposure"]]).astype("f8")
    m = np.column_stack([np.ones(len(t), "f4"), *(faixas(d[f"f{i}"]) for i in range(12))])
    ef = regressao(m, t, y)
    for j, nome in enumerate(colunas):
        p = PUB[nome]
        confere(f"{nome}: efeito ajustado, por regressão", p["oferta"]["ajustado"]["valor"], ef[j], meia(p["oferta"]["ajustado"]))
        confere(f"{nome}: efeito em quem viu, por regressão", p["quem_viu"]["ajustado"]["valor"], ef[j] / ef[2], meia(p["quem_viu"]["ajustado"]))
        confere(f"{nome}: causadas pelo anúncio, por regressão", p["causadas"]["valor"], ef[j] / ef[2] * base["viram"], meia(p["causadas"]))
        previsto = con.execute(f"SELECT efeito_{nome} FROM read_parquet('{NOTAS}') ORDER BY linha").fetchnumpy()[f"efeito_{nome}"]  # noqa: S608 caminho fixo
        g = p["grupos"]
        i = np.argpartition(-previsto, len(t) // 10)[: len(t) // 10]
        confere(f"{nome}: efeito no melhor décimo, por regressão", g["real"][0], regressao(m[i], t[i], y[i])[j], (g["max"][0] - g["min"][0]) / 2)
        confere(f"{nome}: curva fecha no efeito total", p["listas"]["efeito"]["ganho"][-1], p["oferta"]["ajustado"]["valor"], 1e-6)
    for x in RES:
        print(f"{'ok   ' if x['ok'] else 'FALHA'} {x['item']:<52} publicado {x['publicado']:>16,.6f}   refeito {x['refeito']:>16,.6f}   folga {x['folga']:.6f}")
    bons = sum(x["ok"] for x in RES)
    print(f"\n{bons} de {len(RES)} conferências bateram")
    (RAIZ / "observabilidade" / "auditoria.json").write_text(json.dumps(
        {"feita_em": date.today().isoformat(), "conferencias": len(RES), "bateram": bons, "itens": RES}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if bons == len(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
