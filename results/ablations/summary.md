# MNIST validation accuracy

Seed 0, epoch 10. The shared baseline uses Adam at 0.001, He hidden weights
and dropout 0.2. All classifiers use Xavier output weights.

| Run | Validation accuracy | Curve |
|---|---:|---|
| [Baseline](baseline/log.csv) | 98.38% | [Curve](baseline/curves.png) |
| [SGD 0.1](sgd/log.csv) | 97.66% | [Curve](sgd/curves.png) |
| [Nesterov 0.05](nesterov/log.csv) | 98.44% | [Curve](nesterov/curves.png) |
| [AdamW](adamw/log.csv) | 98.40% | [Curve](adamw/curves.png) |
| [Xavier](xavier/log.csv) | 98.62% | [Curve](xavier/curves.png) |
| [Normal σ=0.01](normal/log.csv) | 98.54% | [Curve](normal/curves.png) |
| [Zeros](zeros/log.csv) | 11.96% | [Curve](zeros/curves.png) |
| [p = 0.0](dropout0/log.csv) | 98.44% | [Curve](dropout0/curves.png) |
| [p = 0.5](dropout5/log.csv) | 97.70% | [Curve](dropout5/curves.png) |
| [Adam 0.0001](lr_low/log.csv) | 96.80% | [Curve](lr_low/curves.png) |
| [Adam 0.01](lr_high/log.csv) | 97.50% | [Curve](lr_high/curves.png) |

![Optimizer](optimizer.png)

![Initialization](initialization.png)

![Dropout](dropout.png)

![Learning rate](learning_rate.png)
