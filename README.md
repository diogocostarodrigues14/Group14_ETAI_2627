# ETAI Final Project

A partir de cada compra, o classificador estima se o cliente volta a comprar nos próximos 90 dias. Se a previsão for positiva, o regressor estima quanto o cliente gastará nesse período. A compra atual fica fora do montante previsto.

## Executar o projeto

Usa Python 3.12 a partir da raiz do projeto. Com uv, instala as dependências com `uv sync --locked` e usa `uv run --locked python` nos comandos abaixo. Com o ambiente virtual ativo, basta usar `python`.

| Comando | Resultado |
|---|---|
| `python main.py` | Valida e treina os dois modelos, guarda-os e produz os CSVs. Não executa Optuna. |
| `python main.py predict` | Usa os dois modelos guardados e gera previsões sem os treinar. |
| `python main.py predict --input compras.csv` | Prevê para outro ficheiro com as colunas de `data/raw/test.csv`. |
| `python main_teste2.py` | Executa a classificação de forma independente. |
| `python regression_main.py` | Valida e treina a regressão. Usa o classificador guardado para gerar as previsões condicionais. |
| `python -m pytest -q` | Executa os testes. |

Se as pastas `models/` e `results/` estiverem vazias, começa por `python main.py`.

## Modelos entregues

| Tarefa | Modelo | Configuração | Ficheiro |
|---|---|---|---|
| Classificação | HistGradientBoosting com limiar de 0,45 | [config.yaml](config.yaml) | [model.joblib](models/model.joblib) |
| Regressão | Random Forest com 135 árvores e seis variáveis selecionadas | [config_regression.yaml](config_regression.yaml) | [regression.joblib](models/regression.joblib) |

A regressão reutiliza os hiperparâmetros escolhidos na pesquisa final de 30 ensaios. O tuning e o SHAP da regressão estão desligados por defeito. O [guia de regressão](docs/REGRESSION_GUIDE.md) explica como ativá-los e interpretar os resultados.

## Ficheiros de previsão

| Ficheiro | Conteúdo nesta entrega |
|---|---|
| `results/submission_<modelo>_<execução>.csv` | 986 decisões de classificação, com as colunas do [exemplo de submissão](data/raw/sample_submission.csv). |
| `results/regression/submission_<modelo>_<execução>.csv` | 713 estimativas de despesa em euros, identificadas por `ID`. |
| [combined_predictions.csv](results/combined_predictions.csv) | Todas as 986 compras pela ordem da entrada. A despesa fica em branco nas 273 decisões negativas. |

Os resultados de validação da regressão estão no [histórico de execuções](results/regression/runs.csv) e na [tabela anual](results/regression/yearly_results.csv). Os notebooks mostram as [experiências de seleção](notebooks/01_regression_experiments.ipynb) e a [verificação do modelo entregue](notebooks/02_regression_final.ipynb).
