"""python -m pipeline [ingerir|modelar|publicar]. Sem argumento, roda as três etapas."""
import sys
import time

from . import ingestao, modelar


def publicar():
    from . import publicacao
    publicacao.publicar()


ETAPAS = {"ingerir": ingestao.ingerir, "modelar": modelar.modelar, "publicar": publicar}
for nome in sys.argv[1:] or ETAPAS:
    t = time.time()
    ETAPAS[nome]()
    print(f"{nome}: {time.time() - t:.0f}s", flush=True)
