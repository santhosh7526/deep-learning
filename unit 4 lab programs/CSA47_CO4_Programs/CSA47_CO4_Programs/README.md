# CSA47 CO4 Python Programs

These 16 programs extend the earlier CSA47 Lab Programs ZIP with experiments 49–64. Keep the numbered launchers and implementation files in the same folder.

Use Python 3.10 or later. Open a terminal in this directory:

```bash
python -m pip install -r requirements.txt
python exp49.py --prompt "the product worked perfectly"
python exp54.py --epochs 15
python run.py 59
```

| Experiment | Program and output |
|---|---|
| 49 | Product review sentiment RNN, class metrics and optional prompt prediction |
| 50 | Character-level RNN, next-character accuracy, perplexity and sampled continuation |
| 51 | Stock price RNN, regression metrics and last-window forecast |
| 52 | Electricity demand RNN and next-day forecast |
| 53 | Word-level RNN, next-word accuracy, perplexity and top-three suggestions |
| 54 | RNN versus LSTM on the same sales data |
| 55 | Stock LSTM with MAE, MSE and RMSE |
| 56 | Multivariate weather GRU predicting the chosen target column |
| 57 | Matched RNN, LSTM and GRU comparison |
| 58 | Two-layer stacked RNN with three machine sensor channels |
| 59 | Scalar tanh gradient trace across 40 time steps, plus a log-scale plot |
| 60 | Matched 7-, 14- and 30-step history windows |
| 61 | Eight LSTM settings across learning rates, widths and batch sizes, selected on validation |
| 62 | Electricity RNN error evaluation against persistence |
| 63 | Complaint classification RNN with precision, recall, F1 and confusion matrix |
| 64 | Binary-tree recursive RNN, held-out phrase combinations and predictions |

## Input formats

- Forecasting programs run with reproducible simulated data by default. Pass `--csv data.csv` to use your observations, ordered oldest first with no header. Use `--target 0` for the first column. Experiments 56, 58 and 60 expect at least three columns representing weather or machine readings. The target defaults to the first feature, such as temperature.
- For 49 and 63, pass `--csv messages.csv` with a header containing `text,label`. Provide enough examples per label for both parts of the stratified split. Default texts use templates, so their scores describe an instructional task.
- For 50 and 53, pass `--text corpus.txt` and optionally `--prompt "your starting text"`. The default corpus repeats a short original passage. Use an independent later text block to evaluate meaningful generalization.
- Experiment 64 builds its phrase trees explicitly for the teaching example. It recombines child states bottom-up using shared weights. General sentences would require a syntactic parser and a labelled tree dataset.

Forecasting fits normalization on the first 65% of rows, tunes on the next 15%, and evaluates on the final 20%. Every test forecast uses previously observed readings. The persistence baseline uses the previous target reading as the forecast. The history-length comparison uses identical targets across settings. The target and regression errors use the units of the supplied data. Simulated stock series demonstrate model mechanics.
