# ETAI Final Project

## Regressão da despesa a 90 dias

Na raiz do repositório, executa `uv sync` e depois `uv run python regression_main.py`.

A regressão e a classificação em `main_teste2.py` partilham a limpeza, a engenharia de variáveis, a imputação temporal, os logaritmos e o escalonamento definidos em `config.yaml`. A regressão parte das 29 variáveis numéricas comuns às duas tarefas. Em cada janela de treino, Random Forest, Gradient Boosting e Lasso votam nas variáveis que ajudam a prever `spend_next_90d` para clientes que voltaram a comprar.

O modelo final selecionado é um Random Forest treinado com o feature set
`group_numeric_29`. A comparação utilizou 30 trials Optuna por modelo,
seis anos de validação cronológica (2019–2024) e 2 271 observações
com resultados de compra disponíveis. O Random Forest obteve um MAE
médio de 1 362,68 €, ligeiramente inferior ao Gradient Boosting
(1 366,47 €).

O modelo final está guardado em
`models/regression_shared_random_forest.joblib`. No treino final,
foram selecionadas seis variáveis: `prior_total_spend`,
`prior_mean_purchase_value`, `prior_std_purchase_value`, `spend_90d`,
`spend_365d` e `purchase_month`. As previsões para os clientes
classificados como positivos estão em
`results/regression_shared/predictions_random_forest.csv`.

Usa `uv run python regression_main.py --model-name random_forest` para repetir o processo com Random Forest. Os resultados deste modelo ficam numa pasta própria. A opção `--no-tuning` usa os parâmetros iniciais da floresta e guarda uma versão separada. Esta versão obteve o menor MAE médio anual de 2019 a 2024, com 1 360,33 €.

Consulta o [guia de regressão](docs/REGRESSION_GUIDE.md) para ver os resultados, as opções em `config_regression.yaml` e os comandos de avaliação, treino e previsão.
