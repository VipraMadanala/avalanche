# MNIST validation accuracy

Seed 0, epoch 10. The shared baseline uses Adam at 0.001, He hidden weights
and dropout 0.2. All classifiers use Xavier output weights.

| Run | Validation accuracy | Curve |
|---|---:|---|
| [Baseline](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/baseline/log.csv) | 98.38% | [Curve](curves/baseline.png) |
| [SGD 0.1](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/sgd/log.csv) | 97.66% | [Curve](curves/sgd.png) |
| [Nesterov 0.05](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/nesterov/log.csv) | 98.44% | [Curve](curves/nesterov.png) |
| [AdamW](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/adamw/log.csv) | 98.40% | [Curve](curves/adamw.png) |
| [Xavier](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/xavier/log.csv) | 98.62% | [Curve](curves/xavier.png) |
| [Normal σ=0.01](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/normal/log.csv) | 98.54% | [Curve](curves/normal.png) |
| [Zeros](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/zeros/log.csv) | 11.96% | [Curve](curves/zeros.png) |
| [p = 0.0](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/dropout0/log.csv) | 98.44% | [Curve](curves/dropout0.png) |
| [p = 0.5](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/dropout5/log.csv) | 97.70% | [Curve](curves/dropout5.png) |
| [Adam 0.0001](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/lr_low/log.csv) | 96.80% | [Curve](curves/lr_low.png) |
| [Adam 0.01](https://github.com/VipraMadanala/avalanche/blob/b6594f1464ad69083d89ccd5845d6c99a588622a/results/ablations/lr_high/log.csv) | 97.50% | [Curve](curves/lr_high.png) |

![Optimizer](optimizer.png)

![Initialization](initialization.png)

![Dropout](dropout.png)

![Learning rate](learning_rate.png)
