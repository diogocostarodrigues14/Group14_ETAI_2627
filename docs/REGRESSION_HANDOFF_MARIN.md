# ETAI — integração da regressão com a pipeline do grupo

> **Nota histórica.** O [guia de regressão atual](REGRESSION_GUIDE.md) documenta as transformações partilhadas, a seleção de variáveis e os resultados mais recentes.

Este ficheiro resume o trabalho da regressão para partilhar com a Marin e integrar no repositório comum. A classificação e a aplicação de classificação não foram redesenhadas nesta alteração; continuam sob responsabilidade do Diogo e da Matilde.

## O que estava desalinhado

A primeira implementação da regressão tinha um pré-processamento independente (imputação mediana, `StandardScaler` e preparação própria), uma validação temporal separada e um fluxo de treino distinto. Isso dificultava a ligação entre as duas tarefas e não seguia a orientação da professora de manter o mesmo fio condutor, a pipeline comum e o temporal split.

## O que foi integrado

1. A limpeza de dados chama as mesmas funções partilhadas (`drop_empty_rows`, `drop_duplicate_rows`, `clean_dataset` e `split_features_target`).
2. A regressão reutiliza o `YearlyExpandingWindowSplit` da equipa, com quatro anos iniciais para a validação exterior, dois anos iniciais para a validação interior e gap de 90 dias de calendário.
3. A pesquisa de hiperparâmetros usa o mesmo `tune_pipeline` com Optuna utilizado na classificação.
4. A imputação usa `ImputadorTemporalAvancado` e `PercentileCapper` do grupo, com um adaptador de regressão que trata os registos do mesmo dia como simultâneos.
5. A escala robusta é mantida, mas as codificações derivadas do target de classificação e a variável `CustomerRepurchaseRate` não são aplicadas ao alvo contínuo de despesa.
6. O pré-processador aprende com todas as compras históricas disponíveis no fold; o estimador de despesa só aprende nas compras em que `repeat_purchase_90d = 1` e `spend_next_90d` está observado.
7. O batch de regressão recebe as decisões de classificação por `ID`, valida que o ficheiro contém exatamente todos os IDs do input e produz despesa apenas para as linhas classificadas como positivas.
8. Foi criada uma função `predict_single_purchase` para a futura ligação à interface: a regressão só é executada quando a classificação prevê recompra.

## Decisões de modelação

São comparados Ridge, Decision Tree, Random Forest e Gradient Boosting. A comparação de feature sets para Ridge inclui `all_predictors`, `without_current_basket` e `shared_annual_imputation`. Os outros três algoritmos são avaliados no feature set comum `without_current_basket`.

Os resultados de screening inicialmente reproduzidos usaram apenas um trial Optuna por fold e foram gerados antes da correção final `AnnualSpendCoherenceClipper`, pelo que são apenas evidência histórica de integração e não devem ser usados para escolher o modelo atual. Nessa execução, `without_current_basket` + Ridge teve o menor MAE médio anual (1 347,25 €), seguido de Random Forest (1 372,99 €), Gradient Boosting (1 429,01 €) e Decision Tree (1 486,75 €). Na comparação preliminar de feature sets para Ridge, `without_current_basket` teve 1 347,25 €, `shared_annual_imputation` 1 349,74 € e `all_predictors` 1 358,07 €.

Isto indica Ridge + `without_current_basket` como candidato inicial, não como escolha final. O `config_regression.yaml` pede 10 trials por pesquisa interior. A comparação principal avalia os quatro algoritmos no mesmo feature set (`without_current_basket`); em separado, Ridge é comparado nos três feature sets (`all_predictors`, `without_current_basket` e `shared_annual_imputation`). A seleção definitiva só deve ser aceite depois dessa execução completa.

O holdout interno de 2024–2025 já foi comparado com variantes de imputação nas experiências anteriores, pelo que não é um holdout completamente intocado. Não deve ser usado para mais seleção de features ou hiperparâmetros.

## Ficheiros desta componente

- `config_regression.yaml`
- `regression_main.py`
- `src/regression.py`
- `src/regression_preprocessing.py`
- `src/regression_explainability.py`
- `tests/test_regression.py`
- `docs/REGRESSION_GUIDE.md`
- `requirements.txt` (dependências da instalação comum do projeto)

`src/preprocessing.py` contém apenas uma alteração de compatibilidade: o import de `category_encoders` é opcional para que os módulos de regressão possam ser importados num ambiente sem esse pacote. Se a classificação escolher o encoder `count`, o pacote continua a ser necessário e é declarado em `requirements.txt`. Não foram alterados os modelos, o tuning ou a lógica de previsão da classificação.

## Como executar

Na raiz do repositório:

```powershell
python regression_main.py evaluate --config config_regression.yaml
python regression_main.py train --config config_regression.yaml --trials 10
python regression_main.py predict --config config_regression.yaml --input data/raw/test.csv --classification results/submission.csv --output results/regression_predictions.csv
python -m src.regression_explainability --config config_regression.yaml
python -m pytest -q tests/test_regression.py
```

A primeira execução compara os quatro modelos no mesmo feature set (`without_current_basket`) e, em separado, compara os três feature sets para Ridge, com seis anos de validação completos (2019–2024), gap de 90 dias e 10 trials Optuna por pesquisa interior. Depois de rever `results/regression_model_comparison.csv` e `results/regression_model_selection.yaml`, o comando `train` treina e guarda o modelo escolhido.

## Estado da verificação nesta cópia

- 10 testes dedicados à regressão passaram.
- O batch smoke test criou previsões para 810 IDs positivos do `results/submission.csv` fornecido nesta cópia; todos os IDs coincidiram com os positivos do classificador e todas as despesas foram finitas e não negativas. É uma verificação de integração, não a submissão final.
- SHAP global e local foi executado com um artefacto smoke-test. LIME está implementado, mas não foi executado neste ambiente porque o pacote não estava instalado.
- O artefacto `models/regression_model_smoke_test.joblib` e os ficheiros com o sufixo `smoke` são apenas para verificar integração. Não são o modelo final.
- A avaliação com 10 trials ultrapassou o limite de execução desta sessão antes de concluir. O resultado de seleção final ainda tem de ser gerado no ambiente local do grupo, usando o comando `evaluate` acima.
- Na última execução completa da suite, 19 testes passaram e duas falharam fora dos testes de regressão: uma asserção usa `np.isnan` num `Series` de objetos; outro teste chama `CustomerRepurchaseRate` sem fornecer `y`. Não alterei estes testes nem a lógica de classificação, porque essa parte pertence ao Diogo e à Matilde. Os 10 testes específicos da regressão passaram.
