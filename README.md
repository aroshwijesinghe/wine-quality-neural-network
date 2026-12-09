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

## How to run

The project runs as the notebook [`ANN_Assignment_06_Wine_Quality.ipynb`](ANN_Assignment_06_Wine_Quality.ipynb). The red and white CSVs already live in `wine+quality/`. No environment variables, API keys, database, or separate model file are required.

### Prerequisites

- Python 3.12. The notebook kernel metadata records 3.12.0.
- Git.
- PyTorch, pandas, NumPy, scikit-learn, Matplotlib, and Jupyter. Jupyter installs IPython (imported by the notebook) and the notebook kernel.

The repository does not pin NumPy, Matplotlib, or Jupyter. The outputs saved in the notebook were produced with PyTorch 2.11.0+cpu, scikit-learn 1.6.1, and pandas 2.3.3. Install those three at those versions so the stack matches that run.

On Debian or Ubuntu, the `venv` module is a separate package. If `python3 -m venv` reports that ensurepip is unavailable:

```bash
sudo apt install python3.12-venv
```

### 1. Clone the repository

```bash
git clone https://github.com/aroshwijesinghe/wine-quality-neural-network.git
cd wine-quality-neural-network
```

### 2. Create a virtual environment

Linux and macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows Command Prompt. Use `py -3.12` when the Python launcher is installed; otherwise use `python` if that command is Python 3.12:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the script, allow it for the current window and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

After activation, `python` is the interpreter inside the environment on Linux, macOS, and Windows. The notebook keeps tensors on CPU (`torch.set_num_threads(1)` and `torch.use_deterministic_algorithms(True)`). Install the CPU build of PyTorch 2.11.0, which is the build printed in the saved notebook (`2.11.0+cpu`):

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install pandas==2.3.3 scikit-learn==1.6.1 numpy matplotlib jupyter
```

Run them as two commands. `--index-url` limits the first install to the PyTorch CPU index, which does not host pandas, scikit-learn, NumPy, Matplotlib, or Jupyter.

### 4. Data files

Both tables are already in the clone. They are semicolon-separated, and the notebook reads them with `sep=";"`:

- `wine+quality/winequality-red.csv`
- `wine+quality/winequality-white.csv`

The loader searches, in order, `wine+quality/`, the current directory, `data/`, `work/`, and `../work/`, and uses the first directory that contains both files.

### 5. Start Jupyter and train

From the repository root, with the virtual environment still active:

```bash
python -m jupyter notebook ANN_Assignment_06_Wine_Quality.ipynb
```

The terminal prints a URL on port 8888, usually `http://127.0.0.1:8888`, plus a login token. If 8888 is already in use, Jupyter prints the next free port. Choose the Python 3 kernel from this environment and use **Restart Kernel and Run All Cells**.

With the versions above, the first cell prints:

```text
PyTorch 2.11.0+cpu | scikit-learn 1.6.1 | pandas 2.3.3
```

Later cells show the file audit (1,599 red rows and 4,898 white rows, no missing values), the 3,192 / 1,064 / 1,064 split, the network (3,143 trainable parameters), the training curves, the held-out metrics, a confusion matrix, and five example predictions. Training runs on CPU for at most 120 epochs and stops sooner when validation macro F1 has not improved for 24 epochs.

The figures in [Results](#results) are the outputs saved in the notebook. A re-run uses `SEED = 42` and the same procedure. The restored epoch can still differ from one machine to another: deterministic mode holds inside a single runtime, and NumPy is not pinned.

### Score a new wine

After the training cells have run, call `predict_quality` with a DataFrame that has the 11 chemical columns and `wine_type` (`"red"` or `"white"`). The top softmax probability in the demo is an uncalibrated model score.

### Tests

There is no separate test suite. Running every cell is the check. The notebook asserts 11 chemical inputs, finite values, that every observed score appears on both sides of each split, and that one chemical profile is not placed in two splits. A failed assert stops that cell.

### Troubleshooting

- `FileNotFoundError: Place both wine-quality CSV files in the wine+quality folder or beside this notebook.` The kernel's working directory does not contain both CSVs in any searched folder. Start Jupyter from the repository root so `wine+quality/` is visible. Leave the semicolon delimiter as it is in the files.
- `ModuleNotFoundError` for `torch` or another library means the kernel is not this virtual environment. Start Jupyter with `python -m jupyter` from the activated environment, then pick that Python 3 kernel.
- `ValueError: wine_type must be 'red' or 'white'.` `predict_quality` only accepts those two strings.
- `ValueError: No candidate fold represents all quality scores on both sides.` Each split keeps every score that is present on both sides. The CSVs in this repository satisfy that. Filtering or replacing them so a score disappears raises this error.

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
