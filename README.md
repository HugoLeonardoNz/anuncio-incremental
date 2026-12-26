# O anúncio funcionou?

![ci](https://github.com/HugoLeonardoNz/anuncio-incremental/actions/workflows/ci.yml/badge.svg)

Quanto do resultado creditado a um anúncio aconteceria de qualquer jeito, e para quem vale a pena anunciar. A resposta sai de um experimento real com 13.979.592 pessoas.

Painel: **[hugonazario.com/anuncio](https://hugonazario.com/anuncio/)** · Autor: **Hugo Nazário**

[![Painel](docs/painel.png)](https://hugonazario.com/anuncio/)

| Conversões a mais por mil pessoas que viram o anúncio | | Margem de 95% |
|---|---:|---:|
| Relatório de mídia: quem viu contra quem não viu | 52,5 | 51,8 a 53,2 |
| Teste, conta simples: sorteado contra não sorteado | 32,0 | 30,1 a 33,8 |
| **Teste, com os grupos igualados** | **28,4** | **26,5 a 30,3** |

De 23.031 conversões creditadas, 12.164 foram causadas pelo anúncio: 53 em cada 100, com margem de 49 a 56.

## O que o dado escondia

**O sorteio não é limpo.** As características das pessoas preveem, um pouco, em que grupo elas caíram. A maior diferença é de 0,047 desvio padrão: pequena, mas 32 vezes o que o acaso explica com 14 milhões de linhas. A conta simples, usada em quase todo tutorial desta base, infla o efeito em 39% nas visitas e 15% nas conversões.

**O arquivo é uma colagem.** São 13 trechos seguidos, cada um só de tratados ou só de controle, sem coluna que diga a qual teste pertencem. Tentei separar os testes por essa ordem; dentro dos pares os grupos ficam ainda mais diferentes (até 0,8 desvio), então a separação não se sustenta e o resultado não depende dela.

**Isso me pegou uma vez.** A primeira versão treinava com as primeiras linhas do arquivo. A conferência de equilíbrio depois do ajuste acusou. Hoje a amostra é sorteada, um teste reproduz o erro e a publicação para se os grupos seguirem desiguais.

**O modelo sofisticado perdeu.** Ordenar as pessoas pela chance de converter captura mais efeito do que ordenar pelo efeito previsto. Os 10% do topo da lista simples concentram 88% do efeito.

## Método

```
Hugging Face ── confere SHA-256 e contrato ──► bronze.parquet
   │
   ▼
motor/uplift.py       nota AIPW (efeito ajustado), R-learner (em quem o anúncio funciona)
motor/experimento.py  diferença, estimador de Wald (efeito em quem viu), tamanho de amostra
   │   toda pessoa é avaliada por modelos que nunca a viram
   ▼
pipeline/publicacao.py ── para se os grupos seguirem desiguais ──► saida/anuncio.json ──► painel em React
```

Sem dbt de propósito: é uma tabela só, e o peso está na estatística.

## Conferência

- **`tests/`**: 12 testes em populações simuladas de resposta conhecida. A margem de 95% cobre o valor certo perto de 95% das vezes, anúncio sem efeito dá zero mesmo com sorteio torto, lista ao acaso não ganha do acaso.
- **`auditoria.py`**: refaz os números sem usar `motor/` nem `pipeline/`. O efeito ajustado, que no pipeline vem de árvores, ali vem de regressão linear por faixas. 30 de 30 conferências batem ([resultado](observabilidade/auditoria.json)).

## Rodar

```
pip install -r requirements.txt
python -m pytest -q
python -m pipeline      # baixa 311 MB; cerca de 8 minutos
python auditoria.py     # cerca de 1 minuto
```

## Limites

- A Criteo alterou a amostra por privacidade. O tamanho do efeito vale para esta base e não mede o negócio dela.
- O ajuste corrige só o que as 12 características enxergam. Diferença entre os grupos fora delas continuaria no resultado.
- O efeito em quem viu supõe que a campanha só age sobre quem viu o anúncio.
- A base não traz custo nem valor de conversão; os do simulador são exemplos.

## Fonte

Diemert, Betlei, Renaudin e Amini, *A Large Scale Benchmark for Uplift Modeling*, AdKDD 2018. [Criteo Uplift v2.1](https://huggingface.co/datasets/criteo/criteo-uplift), CC BY-NC-SA 4.0, uso não comercial. O dado bruto não está neste repositório; os agregados em `saida/` seguem a mesma licença.
