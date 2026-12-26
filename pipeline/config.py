from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "data"
ZIP = DADOS / "criteo.csv.gz"
BRONZE = DADOS / "bronze.parquet"
NOTAS = DADOS / "notas.parquet"
SAIDA = RAIZ / "saida" / "anuncio.json"

URL = "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz"
SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
LINHAS = 13_979_592
SORTEIO = 0.85
X = [f"f{i}" for i in range(12)]
ALVOS = {"visita": "visit", "conversao": "conversion"}
DESIGUAL = 0.01  # diferença máxima entre os grupos, em desvios padrão, depois do ajuste
