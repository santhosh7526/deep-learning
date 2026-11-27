# CSA47 Deep Learning · Experiments 65–80

Extract the ZIP and open a terminal in the included folder. Use Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
python exp65.py --epochs 40
python exp73.py
python exp80.py
```

Keep the numbered launchers, run.py, and both implementation files together. Results print to the terminal. Plots, audio, saved arrays and model weights go to outputs/. Pass --output to change the directory.

| Number | Method | Observable result |
|---|---|---|
| 65 | LSTM encoder–decoder, English to Spanish | Held-out exact match and sample translations |
| 66 | RNN versus LSTM on delayed-bit sequences | Accuracy and gradient norms at 8 and 60 steps |
| 67 | PCA on medical attributes | Explained variance, signed loadings and scatterplot |
| 68 | Iris PCA plus logistic regression | Accuracy and macro F1 with and without PCA |
| 69 | Wine dataset PCA | Two-component plot and silhouette of known labels |
| 70 | PCA before customer classification | Matched full-feature and reduced-feature scores |
| 71 | Explained variance threshold | Minimum component count at 95% retained variance |
| 72 | FastICA on synthetic mixtures | Correlation, SI-SDR and saved component arrays |
| 73 | Two-channel audio separation | Separated mono WAV files and reference-based quality |
| 74 | PCA versus ICA | Covariance, kurtosis and source recovery metrics |
| 75 | Factor analysis on student indicators | Rotated loadings and factor interpretations |
| 76 | Factor analysis on purchasing indicators | Rotated loadings and factor interpretations |
| 77 | PCA versus factor analysis | Held-out reconstruction MSE at the same dimension |
| 78 | Multivariate Gaussian simulation | Estimated mean, covariance and chi-square check |
| 79 | Gaussian mixture clustering | BIC, segment counts and posterior memberships |
| 80 | Medical tabular MLP benchmark | Class metrics, confusion matrix, ROC AUC and saved model |

Experiment 65 supports a UTF-8 CSV with source,target columns via --parallel. The default data are generated from a small phrase inventory. Exact match uses one canonical test reference and can penalize valid alternatives. Experiment 66 uses the same simulated examples across models and runs every setting at the same epoch budget. A model can still fail on the longest sequence, which is part of the comparison.

Experiment 73 defaults to synthetic voice-like signals. For real recordings use --wav microphones.wav. Optionally use --reference clean_sources.wav for a two-channel, sample-aligned reference recorded at the same sample rate. ICA assumes an approximately instantaneous linear mixture and cannot recover named sources or fixed signs without references.

Experiments 70, 72–76, 78 and 79 use simulated examples. Experiments 67, 68, 69, 71, 77 and 80 use datasets bundled with scikit-learn. Experiment 80 is an educational research benchmark. Its test metrics measure performance on this dataset and do not establish suitability for clinical decisions.
