# NumPy Classifier from Scratch

A multiclass classifier written from scratch in NumPy. The model is softmax regression trained with mini-batch gradient descent, and no scikit-learn model is used anywhere in the project. scikit-learn appears in exactly two places, only to load the handwritten digits dataset and to split it into train and test, so the result can be compared with a library implementation later.

Everything that makes the classifier work is hand-written in `numpy_classifier_from_scratch.py`:

- standardisation of the features, with the mean and standard deviation taken from the training set only, so no information from the test set leaks into training
- the softmax function, with the row-max shift that keeps `exp` from overflowing
- cross-entropy loss, with the log clipped so `log(0)` cannot happen
- the analytic gradients of the loss with respect to the weights and the bias
- the L2 penalty, in both the loss and the gradient
- mini-batch gradient descent with a fresh shuffle at every epoch
- prediction, accuracy, the confusion matrix, and per-class precision, recall and F1

## Dataset

The handwritten digits dataset that ships with scikit-learn: 1797 samples, 64 features per sample (8x8 pixel images of a digit), 10 classes. It is split 75/25 into 1347 training samples and 450 test samples, stratified so both sets keep the same class balance.

## Results

| set | accuracy |
| --- | --- |
| train | 1.0000 |
| test | 0.9711 |

The test number is the one that counts. The model gets 100% of the data it trained on and 97.11% of data it has never seen, and that gap is overfitting. With 64 features and 1347 training samples, a linear model with one weight per feature per class has enough freedom to fit the training set exactly, noise included. The 0.9711 is the honest figure, because none of those 450 samples was used to fit anything.

All 13 test errors are confusions between digits that look alike. Eight of them involve the 8: it is read as a 1 three times and as a 2 once, a 1 is read as an 8 twice, and one 6 and one 9 are also read as an 8. The other five are a 9 taken for a 7, a 1 taken for a 3 and for a 4, and a 4 and a 5 taken for a 9. Nothing is confused between digits with different shapes, which is what a hand-written linear classifier should do on this dataset. Class 8 is the weakest of the ten, with the lowest precision and recall.

Hyperparameters: learning rate 0.3, 300 epochs, batch size 64, L2 strength 1e-4, seed 42.

## Figures

Training loss over 300 epochs. It drops sharply in the first 20 epochs and then flattens out, which is the model running out of easy gains.

![Training loss](figures/01_training_loss.png)

Confusion matrix on the 450 test samples. The diagonal is where the model is right, and the few numbers off it are the errors listed above.

![Confusion matrix on the test set](figures/02_confusion_matrix.png)

## How to run it

The project is one file. Clone the repository, install the three packages, and run it:

```bash
git clone https://github.com/abdallahmohmed276-dot/numpy-classifier-from-scratch.git
cd numpy-classifier-from-scratch
python -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python numpy_classifier_from_scratch.py
```

It prints the dataset summary, the loss every 50 epochs, the train and test accuracy, the per-class report and the confusion matrix. The two figures are written into `figures/` next to the script. The run takes a few seconds on a laptop CPU.

If matplotlib is not installed the script still runs and skips the figures, printing a line to say so. NumPy and scikit-learn are required.

## Files

```
numpy_classifier_from_scratch.py   the whole project: model, scaling, training, evaluation, plots
requirements.txt                   numpy, scikit-learn, matplotlib
figures/01_training_loss.png       training loss curve
figures/02_confusion_matrix.png    confusion matrix on the test set
```
