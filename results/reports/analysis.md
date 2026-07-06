# TabFM Evaluation Analysis

## Executive summary

TabFM was not included in this run, likely because the optional TabFM dependency was not installed or failed to load. Classical baselines were still benchmarked successfully.

## Models evaluated

- LogisticRegression
- RandomForest
- Ridge

## Main benchmark results

| dataset            | task           | model              |   n_rows |   n_features |   train_rows |   test_rows |     seconds |   peak_memory_mb |   primary_metric |   accuracy |    roc_auc |    log_loss |   brier_score | error                                        |
|:-------------------|:---------------|:-------------------|---------:|-------------:|-------------:|------------:|------------:|-----------------:|-----------------:|-----------:|-----------:|------------:|--------------:|:---------------------------------------------|
| breast_cancer      | classification | LogisticRegression |      569 |           30 |          426 |         143 |   0.0419029 |         0.571398 |         0.997694 |   0.986014 |   0.997694 |   0.0678689 |     0.0180669 | nan                                          |
| breast_cancer      | classification | RandomForest       |      569 |           30 |          426 |         143 |   2.00438   |         1.14229  |         0.994864 |   0.958042 |   0.994864 |   0.104549  |     0.0296166 | nan                                          |
| california_housing | regression     | Ridge              |     5000 |            8 |         3750 |        1250 | nan         |       nan        |       nan        | nan        | nan        | nan         |   nan         | got an unexpected keyword argument 'squared' |
| california_housing | regression     | RandomForest       |     5000 |            8 |         3750 |        1250 | nan         |       nan        |       nan        | nan        | nan        | nan         |   nan         | got an unexpected keyword argument 'squared' |

## Low-data train-size sweep

This test checks whether models remain useful when only a small number of labelled rows are available.

| dataset            | task           | model              |   train_size |     seconds |   peak_memory_mb |   accuracy |    roc_auc |    log_loss |   brier_score | error                                        |
|:-------------------|:---------------|:-------------------|-------------:|------------:|-----------------:|-----------:|-----------:|------------:|--------------:|:---------------------------------------------|
| breast_cancer      | classification | LogisticRegression |           32 |   0.0311632 |         0.171541 |   0.965035 |   0.996017 |   0.123413  |     0.0315038 | nan                                          |
| breast_cancer      | classification | RandomForest       |           32 |   1.97884   |         0.670706 |   0.916084 |   0.988994 |   0.227052  |     0.0637979 | nan                                          |
| breast_cancer      | classification | LogisticRegression |           64 |   0.035861  |         0.168549 |   0.951049 |   0.99434  |   0.115186  |     0.0339692 | nan                                          |
| breast_cancer      | classification | RandomForest       |           64 |   2.01161   |         0.70879  |   0.937063 |   0.989099 |   0.169378  |     0.0510382 | nan                                          |
| breast_cancer      | classification | LogisticRegression |          128 |   0.0338605 |         0.203847 |   0.965035 |   0.995597 |   0.0969556 |     0.0289827 | nan                                          |
| breast_cancer      | classification | RandomForest       |          128 |   2.08638   |         0.781399 |   0.944056 |   0.989308 |   0.137471  |     0.0419574 | nan                                          |
| california_housing | regression     | Ridge              |           32 | nan         |       nan        | nan        | nan        | nan         |   nan         | got an unexpected keyword argument 'squared' |
| california_housing | regression     | RandomForest       |           32 | nan         |       nan        | nan        | nan        | nan         |   nan         | got an unexpected keyword argument 'squared' |
| california_housing | regression     | Ridge              |           64 | nan         |       nan        | nan        | nan        | nan         |   nan         | got an unexpected keyword argument 'squared' |
| california_housing | regression     | RandomForest       |           64 | nan         |       nan        | nan        | nan        | nan         |   nan         | got an unexpected keyword argument 'squared' |
| california_housing | regression     | Ridge              |          128 | nan         |       nan        | nan        | nan        | nan         |   nan         | got an unexpected keyword argument 'squared' |
| california_housing | regression     | RandomForest       |          128 | nan         |       nan        | nan        | nan        | nan         |   nan         | got an unexpected keyword argument 'squared' |
| california_housing | regression     | Ridge              |          512 | nan         |       nan        | nan        | nan        | nan         |   nan         | got an unexpected keyword argument 'squared' |
| california_housing | regression     | RandomForest       |          512 | nan         |       nan        | nan        | nan        | nan         |   nan         | got an unexpected keyword argument 'squared' |
| california_housing | regression     | Ridge              |         1024 | nan         |       nan        | nan        | nan        | nan         |   nan         | got an unexpected keyword argument 'squared' |
| california_housing | regression     | RandomForest       |         1024 | nan         |       nan        | nan        | nan        | nan         |   nan         | got an unexpected keyword argument 'squared' |

## Interpretation guide

- If TabFM performs well at low train sizes, it is useful as a fast first baseline.
- If classical models win after full training, the conclusion is not failure; it means tuning still has value.
- If TabFM has higher latency or memory, report that clearly because enterprise usefulness is not only accuracy.
- If calibration is weak, be cautious in high-stakes applications where probability quality matters.

## LinkedIn-ready takeaway

TabFM should be evaluated as a workflow shift, not just a leaderboard model: it can reduce the time from table to usable baseline, while classical models may still remain preferable for optimized production systems.