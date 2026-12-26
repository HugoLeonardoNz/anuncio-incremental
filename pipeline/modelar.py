"""Bronze → notas: efeito ajustado e previsões por pessoa, cada uma feita por modelo que nunca a viu."""
from __future__ import annotations

import os
import time

import duckdb
import numpy as np

from motor import uplift

from . import config as C


def carregar(con):
    d = con.execute("SELECT * FROM b ORDER BY linha").fetchnumpy()
    x = np.column_stack([d.pop(c).astype("f4") for c in C.X])
    return x, {k: v.astype("i1") for k, v in d.items() if k != "linha"}


def modelar() -> None:
    con = duckdb.connect(config={"memory_limit": "3GB"})
    con.execute(f"CREATE VIEW b AS SELECT * FROM read_parquet('{C.BRONZE.as_posix()}')")  # noqa: S608 caminho fixo
    x, d = carregar(con)
    t0 = time.time()
    alvos = {k: d[c] for k, c in C.ALVOS.items()} | {"viu": d["exposure"]}
    p = uplift.estimar(x, d["treatment"], alvos, tuple(C.ALVOS), avisar=lambda s: print(f"  {time.time() - t0:.0f}s {s}", flush=True))
    cols = {f"nota_{k}": v for k, v in p.nota.items()}
    for k in C.ALVOS:
        cols |= {f"efeito_{k}": p.efeito[k], f"chance_{k}": p.chance[k]}
    cols["sorteio"] = p.sorteio
    tab = {"linha": np.arange(1, len(x) + 1)} | cols
    con.register("t", tab)
    tmp = C.NOTAS.with_suffix(".tmp")
    con.execute(f"COPY (SELECT * FROM t) TO '{tmp.as_posix()}' (FORMAT parquet)")  # noqa: S608 caminho fixo
    os.replace(tmp, C.NOTAS)
