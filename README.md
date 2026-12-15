# ETAI Final Project

## Regressão da despesa a 90 dias

Na raiz do repositório, executa `uv sync` e depois `uv run python regression_main.py`.

A regressão e a classificação em `main_teste2.py` partilham a limpeza, a engenharia de variáveis, a imputação temporal, os logaritmos e o escalonamento definidos em `config.yaml`. A regressão parte das 29 variáveis numéricas comuns às duas tarefas. Em cada janela de treino, Random Forest, Gradient Boosting e Lasso votam nas variáveis que ajudam a prever `spend_next_90d` para clientes que voltaram a comprar.

O comando compara a mediana, o modelo com parâmetros iniciais e o modelo afinado com Optuna. Guarda o modelo em `models/regression_shared.joblib` e os resultados em `results/regression_shared/`. Quando existe `results/regression_shared/classification.csv`, gera também `predictions.csv` com as compras classificadas como positivas, associadas por `ID`.

Usa `uv run python regression_main.py --model-name random_forest` para repetir o processo com Random Forest. Os resultados deste modelo ficam numa pasta própria. A opção `--no-tuning` usa os parâmetros iniciais da floresta e guarda uma versão separada. Esta versão obteve o menor MAE médio anual de 2019 a 2024, com 1 360,33 €.

Consulta o [guia de regressão](docs/REGRESSION_GUIDE.md) para ver os resultados, as opções em `config_regression.yaml` e os comandos de avaliação, treino e previsão.
