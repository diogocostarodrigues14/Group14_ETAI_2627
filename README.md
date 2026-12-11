# ETAI Final Project

## Regressão da despesa a 90 dias

Na raiz do repositório, instala o ambiente com `uv sync` e executa os comandos seguintes. Funcionam em Windows e macOS com o ambiente do projeto.

```text
uv run python -m src.regression train
uv run python -m src.regression predict --input data/raw/test.csv --classification results/submission.csv
```

O treino guarda o Ridge original, com alfa 100 e imputação pela mediana, em `models/regression.joblib`. Por defeito, usa como referência a primeira data do `test.csv` e ajusta o modelo com os regressos datados cuja despesa é conhecida e cuja janela de 90 dias já terminou. Para reproduzir o treino do teste interno, usa `uv run python -m src.regression train --as-of 2024-01-01 --model models/regression_holdout.joblib`.

A previsão carrega o modelo guardado. O ficheiro de classificação deve conter `ID` e `repeat_purchase_90d`, com uma decisão por ID do lote. A regressão escreve apenas as compras com decisão 1 em `results/spend_predictions.csv`. Para um CSV que já contém apenas compras selecionadas, basta usar `predict --input compras_selecionadas.csv`. As opções `--model` e `--output` permitem escolher outros ficheiros.

Para repetir a comparação de modelos e a avaliação cronológica, executa `uv run python -m src.regression evaluate`.
