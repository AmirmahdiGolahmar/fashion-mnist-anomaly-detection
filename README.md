# Clothing Anomaly Detection with a Convolutional Autoencoder

A convolutional autoencoder (PyTorch) is trained **only on trousers** from Fashion-MNIST. Images it reconstructs badly are flagged as anomalies.

> Course project for *Fundamentals of Computational Intelligence*, Amirkabir University of Technology (Tehran Polytechnic), Computer Engineering Department.

![Mistakes of the model](figures/q4_mistakes.png)

## Method

- **Data:** the 6,000 training trousers are split 70/15/15 into training, validation and threshold sets (seed 42). The test set is used only for the final evaluation.
- **Model:** two strided `Conv2d` layers (28 → 14 → 7), a 32-value bottleneck and two `ConvTranspose2d` layers back to 28×28. A second model with a bottleneck of 8 is trained for comparison.
- **Training:** MSE loss, Adam, learning rate 0.001, batch size 64, 60 epochs. The weights of the best validation epoch are kept.
- **Decision:** an image is flagged if its MSE is above the 95th percentile of the errors on the threshold set (0.009489).

## Results (10,000 test images)

| | Value |
|---|---|
| Anomalies detected | 95.6% (8,605 / 9,000) |
| Trousers flagged by mistake | 6.6% (66 / 1,000) |
| Hardest class | Dress: 27.5% accepted by mistake |
| Bags accepted by mistake | 0.2% |

![Flagged images per class](figures/q4_flagged_per_class.png)

## Files

```
├── Project2.ipynb     # all code, plots and short analysis
├── figures/           # plots saved by the notebook
├── models/            # best weights of both models
└── requirements.txt
```

## Run

1. Download [Fashion-MNIST from Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist) and put the four `*-ubyte` files in `archive/`.
2. Install the packages and open the notebook:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Project2.ipynb
```

No GPU is needed; a full run takes about 1.5 minutes on a laptop CPU.
