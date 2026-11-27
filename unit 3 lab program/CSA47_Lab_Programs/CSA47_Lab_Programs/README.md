# CSA47 Deep Learning Lab Programs

This folder contains Python solutions for all 35 experiments supplied in the lab list. The source list skips 12–24, so the files preserve the original numbers.

## Install and run

1. Extract the ZIP and open a terminal inside `CSA47_Lab_Programs`.
2. Use Python 3.10–3.12 and install the requirements:

   ```text
   python -m pip install -r requirements.txt
   ```

   For a CPU-only PyTorch installation, install the matching versions first:
   ```text
   python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
   ```

3. Run a numbered file, or pass the experiment number to the launcher:

   ```text
   python exp01.py
   python exp26.py --epochs 20
   python run.py 42 --epochs 12
   ```

The numbered files are launchers. The implementations are in `foundations.py`, `networks.py`, `vision.py` and `sequences.py`. The shared training loop is in `common.py`. All files belong in the same directory. Plots and applicable saved models go to `outputs/` by default. Pass `--help` for options.

## Programs

| No. | Program | Main output |
|---:|---|---|
| 1 | Robot vector movement | Displacement and final 3D position |
| 2 | Matrix transformations | Both transform orders and transpose identity |
| 3 | Matrix suitability | Determinant, rank, inverse and toy modular invertibility |
| 4 | Page ranking | Eigenvalues, stationary eigenvector and page ranking |
| 5 | Customer similarity | Pairwise dot products and cosine similarities |
| 6 | Distance metrics | Euclidean and Manhattan nearest-customer comparison |
| 7 | Marks statistics | Mean, population variance and standard deviation |
| 8 | Machine defects | Conditional probability for each machine |
| 9 | Bayes' theorem | Positive predictive value for hypothetical inputs |
| 10 | Simulated temperatures | Histogram, normal density and KS test |
| 11 | Loan classification entropy | Binary entropy in bits |
| 25 | XOR network | Hidden activations and four correct predictions |
| 26 | Iris MLP | Train/test metrics and class report |
| 27 | Activation functions | Sigmoid, tanh and ReLU plot |
| 28 | Churn activation comparison | Matched seed and split, three training curves |
| 29 | Manual forward propagation | Hidden values, logits and class probabilities |
| 30 | Manual backpropagation | NumPy gradients, loss and digit classification accuracy |
| 31 | House-price regression | Actual, predicted, residual, RMSE and MAE |
| 32 | Fraud classification | BCE, per-class metrics and confusion matrix |
| 33 | Optimizers | Matched SGD, RMSprop and Adam runs with loss threshold and plot |
| 34 | MNIST feedforward network | Test accuracy and digit confusion matrix |
| 35 | Dropout | Baseline and dropout train/test comparisons |
| 36 | L2 regularization | Weight norms and train/test comparisons |
| 37 | Medical tabular classifier | Dropout comparison on Wisconsin breast cancer data |
| 38 | MNIST CNN | Test accuracy and per-digit precision, recall and F1 |
| 39 | Convolution and pooling | Sobel feature map and pooled values |
| 40 | Pooling comparison | Max versus average pooled values |
| 41 | Cat/dog CNN | Class report, model checkpoint and optional image classification |
| 42 | Filter comparison | A 2×2 grid over kernel size and width, plus loss curves |
| 43 | Image classification metrics | Accuracy, precision, recall, F1 and confusion matrix |
| 44 | Batch normalization | Baseline and normalized CNN loss curves and accuracy |
| 45 | Image augmentation | Baseline versus rotation/flip/zoom using the same fixed split |
| 46 | Plant-image transfer learning | ImageNet ResNet-18 backbone with a newly trained head |
| 47 | Sensor RNN | Accuracy on original sequences and reversed sequences |
| 48 | Temperature RNN | Chronological next-day test, persistence baseline and forecast |

## Data options

- **34 and 38 (MNIST):** Download on first run and reuse the cache in `data/`. Default caps are 10,000 official training and 2,000 official test examples, selected with a fixed seed. Pass `--limit 60000 --test-limit 10000` for the full official splits.
- **41 (cats and dogs):** Put labelled images in `pets/cats/` and `pets/dogs/`. Use `python exp41.py --images pets --epochs 12 --predict new_photo.jpg`. The prediction argument is optional.
- **46 (plant diseases):** Put images into class folders such as `leaves/Tomato_healthy/` and `leaves/Tomato_late_blight/`. Use `python exp46.py --images leaves --epochs 8`. The program downloads pretrained weights on first run. Use at least several images per class so both sides of the stratified split have examples. Divide photographs of the same leaf or scene by group in an operational study.
- **48 (temperature):** Use `python exp48.py --series temperatures.csv` to supply a single column of daily values ordered oldest first, with no header. The test is one-day-ahead with actual observed history, including previous test-period observations.
- **28, 31–33, 35–36, 42–45, 47 and default 48:** Reproducible simulations demonstrate the requested algorithms. The medical-image simulations are grayscale shapes and textures. Their scores describe the simulation only.
- **26, 30 and 37:** Use datasets bundled with scikit-learn. Other foundation and forward-pass programs have small hard-coded examples you can edit.

Training uses seed 42. Classification comparisons use a fixed stratified holdout and identical splits across configurations. The test metrics printed during training are descriptive. Choose settings on a separate validation set for formal model selection. Performance and plots depend on the data and epoch budget.
