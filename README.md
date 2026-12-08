# Wine Quality Neural Network

Predict the sensory quality score of a red or white wine from routine laboratory measurements with a small PyTorch network.

[![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Coursework for **CM 3710 · Artificial Neural Networks · Assignment 06**, University of Moratuwa, Faculty of Information Technology. Author: **Arosh Wijesinghe**.

## What it does

[`ANN_Assignment_06_Wine_Quality.ipynb`](ANN_Assignment_06_Wine_Quality.ipynb) trains a multiclass classifier on the [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) dataset (red and white Vinho Verde). Each wine is described by 11 physicochemical tests. Wine type comes from the source file and is encoded as one binary input, so a prediction needs that flag as well as the lab values. The model predicts the integer scores that actually appear in the files: 3, 4, 5, 6, 7, 8, and 9.

Exact duplicate rows are dropped so repeated copies do not get extra weight. Rows that share the same 12 inputs stay in the same split, which keeps a repeated chemical profile from appearing in both training and test and keeps cases where experts disagreed. A seeded stratified group split (`SEED = 42`) holds out about 60% for training, 20% for validation, and 20% for test. Chemical features are standardized with the training-set mean and standard deviation. The validation macro F1 selects the checkpoint. The test set is reserved for the final metrics and a short prediction demo.

## Key features

- Feed-forward network: 12 inputs, hidden layers of 64 and 32 units with ReLU and dropout (0.15), and one logit per observed score (3,143 trainable parameters)
- Cross-entropy with inverse-square-root class weights, so rare scores receive extra weight without the full amplification of inverse-frequency weighting
- AdamW (learning rate 0.001, weight decay 0.001), batch size 64, and early stopping on validation macro F1 (patience 24, at most 120 epochs)
- Deterministic CPU training (`torch.use_deterministic_algorithms(True)`, one thread)
- Majority-class baseline, plus mean absolute error and the share of predictions within one score point, because the scores are ordered
- Five fixed-seed examples from the held-out split, predicted from wine type and the 11 measurements only

## Tech stack

Python 3 · PyTorch · pandas · NumPy · scikit-learn · Matplotlib · Jupyter

The outputs saved in the notebook are a complete CPU run on PyTorch 2.11.0, scikit-learn 1.6.1, and pandas 2.3.3. Plots (training score counts, loss and macro F1 curves, and the test confusion matrix) are rendered inline in the notebook.

## Results

On the saved run the network trained for 109 epochs and restored epoch 85 (validation macro F1 0.293; training macro F1 at that epoch 0.567). Held-out test set: 1,064 wines. Figures below are the values printed in the notebook, rounded to three decimals.

| Metric | Majority baseline | PyTorch ANN |
| --- | ---: | ---: |
| Accuracy | 0.452 | 0.550 |
| Macro F1 | 0.089 | 0.287 |
| Weighted F1 | 0.281 | 0.548 |
| Balanced accuracy | 0.143 | 0.293 |
| Mean absolute error (points) | 0.622 | 0.515 |
| Within one point | 0.931 | 0.945 |

The most frequent test error was a true score of 6 predicted as 5 (118 wines). Scores 3 and 9 have 5 and 1 test wines, so recall on those classes is unstable. The notebook treats these figures as one held-out split, with limited evidence on the rarest scores.

After duplicate removal the saved split is 3,192 train / 1,064 validation / 1,064 test, from 1,599 red rows (240 exact duplicates) and 4,898 white rows (937 exact duplicates). There are no missing values.

## Getting started

The red and white CSVs already live in `wine+quality/`. The notebook looks there first, then beside itself, then in `data/`, `work/`, and `../work/`.

```bash
git clone https://github.com/aroshwijesinghe/wine-quality-neural-network.git
cd wine-quality-neural-network
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install torch pandas numpy scikit-learn matplotlib jupyter
jupyter notebook ANN_Assignment_06_Wine_Quality.ipynb
```

In Jupyter, choose a Python 3 kernel and use **Restart Kernel and Run All Cells**. Training runs on CPU. Re-running reproduces the saved outputs when the same package stack and seed are used; a different PyTorch build can change the checkpoint slightly because the training loop is deterministic only within one runtime.

To score a new wine, call `predict_quality` with a DataFrame that has the 11 chemical columns and `wine_type` (`"red"` or `"white"`). The top softmax probability in the demo is an uncalibrated model score.

## Project structure

```
.
├── ANN_Assignment_06_Wine_Quality.ipynb   # load, split, train, evaluate, demo
├── wine+quality/
│   ├── winequality-red.csv                # 1,599 red wines, semicolon-separated
│   ├── winequality-white.csv              # 4,898 white wines, semicolon-separated
│   └── winequality.names                  # UCI data dictionary and citation
├── LICENSE
└── README.md
```

## Data

Physicochemical inputs: fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, and alcohol. The output is a sensory quality score (median of at least three expert ratings).

Please cite the source if you use the data:

> P. Cortez, A. Cerdeira, F. Almeida, T. Matos, and J. Reis. Modeling wine preferences by data mining from physicochemical properties. *Decision Support Systems*, Elsevier, 47(4):547–553, 2009. [doi:10.1016/j.dss.2009.05.016](https://doi.org/10.1016/j.dss.2009.05.016)

## License

The notebook and this documentation are released under the [MIT License](LICENSE). Copyright (c) 2026 Arosh Wijesinghe.

The wine tables are the public UCI Wine Quality dataset. Keep the citation above when you reuse them.
