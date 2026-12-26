"""Hugging Face → bronze: baixa, confere o hash e o contrato, grava em Parquet com número de linha."""
from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request

import duckdb

from . import config as C


class ContratoQuebrado(RuntimeError):
    pass


def conferir_hash(caminho) -> None:
    with open(caminho, "rb") as f:
        achado = hashlib.file_digest(f, "sha256").hexdigest()
    if achado != C.SHA256:
        raise ContratoQuebrado(f"sha256 {achado}, esperado {C.SHA256}")


def conferir_tabela(con, tabela: str, linhas: int | None = C.LINHAS) -> None:
    """O que precisa ser verdade para as contas valerem. Falhou, para."""
    cols = [c[0] for c in con.execute(f"DESCRIBE {tabela}").fetchall() if c[0] != "linha"]
    if cols != [*C.X, "treatment", "conversion", "visit", "exposure"]:
        raise ContratoQuebrado(f"colunas mudaram: {cols}")
    nulos = " + ".join(f"count(*) FILTER ({c} IS NULL)" for c in cols)
    binarias = " OR ".join(f"{c} NOT IN (0, 1)" for c in cols[-4:])
    n, vazios, fora, controle_viu, compra_sem_visita = con.execute(
        f"SELECT count(*), {nulos}, count(*) FILTER ({binarias}), count(*) FILTER (treatment = 0 AND exposure = 1), "  # noqa: S608 colunas fixas no código
        f"count(*) FILTER (conversion = 1 AND visit = 0) FROM {tabela}").fetchone()
    for ruim, texto in ((linhas is not None and n != linhas, f"{n} linhas"), (vazios, "valor vazio"), (fora, "marcação fora de 0 e 1"),
                        (controle_viu, "controle viu anúncio"), (compra_sem_visita, "conversão sem visita")):
        if ruim:
            raise ContratoQuebrado(texto)


def ingerir() -> None:
    if C.BRONZE.exists():
        return
    C.DADOS.mkdir(exist_ok=True)
    if not C.ZIP.exists():
        tmp = C.ZIP.with_suffix(".tmp")
        with urllib.request.urlopen(C.URL, timeout=60) as r, open(tmp, "wb") as f:  # noqa: S310 endereço https fixo
            shutil.copyfileobj(r, f)
        os.replace(tmp, C.ZIP)
    conferir_hash(C.ZIP)
    con = duckdb.connect(config={"memory_limit": "3GB", "preserve_insertion_order": True})
    tmp = C.BRONZE.with_suffix(".tmp")
    con.execute(f"COPY (SELECT row_number() OVER () AS linha, * FROM read_csv('{C.ZIP.as_posix()}')) TO '{tmp.as_posix()}' (FORMAT parquet)")  # noqa: S608 caminho fixo
    con.execute(f"CREATE VIEW b AS SELECT * FROM read_parquet('{tmp.as_posix()}')")  # noqa: S608 caminho fixo
    conferir_tabela(con, "b")
    con.close()
    os.replace(tmp, C.BRONZE)
