# Wall-Following Robot Navigation with a Back-Propagation Neural Network

A neural network written from scratch in NumPy (no deep-learning framework) that predicts a mobile robot's
movement command from its 24 ultrasound sensor readings.

> Course project for **ISP560 Machine Learning**, UiTM Shah Alam (group project).
> Contributors: MUHAMMAD AZIZAN ARIF BIN MOHD AZIZI, MUHAMAD EZUAN HAKIM, AMIRUL HAZIM, ABDUL DANIAL HAIKAL, FREDERICK CHONG

## Problem
A SCITOS G5 robot follows a wall around a room. At each time step the 24 ultrasound sensors around its waist give
distance readings, and the goal is to predict which of four commands the robot should take:
`Move-Forward`, `Slight-Right-Turn`, `Sharp-Right-Turn`, `Slight-Left-Turn`.
The dataset's authors report that this task is not linearly separable, which is why a non-linear network is used.

## Dataset
UCI *Wall-Following Robot Navigation Data* - 5,456 samples, 24 numeric features. Not included in this repo;
see [`data/README.md`](data/README.md) for the download link and citation.
Class counts: Move-Forward 2,205 / Sharp-Right-Turn 2,097 / Slight-Right-Turn 826 / Slight-Left-Turn 328,
so the classes are imbalanced.

## Approach
- **Model:** 24 inputs -> 60 sigmoid hidden units -> 4 sigmoid outputs, trained with batch gradient descent
  and back-propagation on squared error. Forward pass, back-propagation and weight updates are all implemented by hand.
- **Preprocessing:** stratified 80/20 train/test split, then standardisation (`StandardScaler`) fitted on the
  training set only; labels are one-hot encoded.
- **Training details:** Xavier uniform weight initialisation, learning rate 4.0, 5,000 epochs, gradient averaged over
  the training set.

## Results
Test accuracy with the default settings is about **91%** (91.9% with seed 42; 90.6%, 90.7% and 91.2% with seeds 1, 2 and 3).

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Move-Forward | 0.89 | 0.93 | 0.91 | 441 |
| Sharp-Right-Turn | 0.96 | 0.92 | 0.94 | 420 |
| Slight-Left-Turn | 0.91 | 0.91 | 0.91 | 66 |
| Slight-Right-Turn | 0.91 | 0.88 | 0.90 | 165 |

Full report and confusion matrix: [`results/classification_report.txt`](results/classification_report.txt).
Learning curve: [`results/learning_curve.png`](results/learning_curve.png).

### Effect of learning rate and hidden units
Test accuracy on two random seeds (`experiments/lr_sweep.py`):

| Hidden units | Learning rate | Accuracy (seed 42) | Accuracy (seed 1) |
|---|---|---|---|
| 60 | 0.1 | 71.4% | 72.3% |
| 60 | 0.9 | 88.7% | 87.0% |
| 60 | 2.0 | 91.9% | 90.0% |
| 60 | 4.0 | 91.9% | 90.6% |
| 15 | 0.9 | 87.7% | 85.5% |
| 15 | 4.0 | 89.7% | 88.6% |

## How to run
```bash
pip install -r requirements.txt
# put sensor_readings_24.data in data/ (see data/README.md)
python train_bpnn.py --data data/sensor_readings_24.data
# options: --hidden 60 --lr 4.0 --epochs 5000 --test-size 0.2 --seed 42
python experiments/lr_sweep.py --data data/sensor_readings_24.data   # reproduces the table above
```

## What I learned and what I'd do differently
I implemented the network (forward pass and back-propagation) in NumPy and tuned its hyperparameters. Re-running the
experiments showed that learning rate mattered most: with the gradient averaged over the training set, 0.1 gave about
71% accuracy, 0.9 gave 87-89%, and values around 2-4 gave roughly 90-92%. With 0.9 the training loss was still falling
at 5,000 epochs, so the model was under-trained, not over-fitted. My first version (summed gradient, learning rate
0.001) was effectively the same as a learning rate of about 4 on averaged gradients, which is why it scored higher than
my later "improved" version. More hidden units (60 vs 15) helped a little. Most errors were between Move-Forward and
Sharp-Right-Turn, and Slight-Right-Turn predicted as Move-Forward; my guess is that neighbouring commands have similar
sensor patterns, but I haven't tested this. I chose learning rates by looking at test accuracy, so a proper validation
split or cross-validation would be needed for a final number.

## Limitations / next steps
- Learning rates were compared on the test split, so the reported accuracy is slightly optimistic.
- Results come from a single train/test split per seed; k-fold cross-validation would give a more reliable estimate.
- Sigmoid outputs with squared error were used because they match the course material; softmax with cross-entropy
  is the usual choice for multi-class classification and is worth comparing.
- Classes are imbalanced; the smallest class (Slight-Left-Turn) has only 66 test samples, so its scores are noisy.
- The dataset's authors found short-term memory (past inputs or recurrent networks) improves this task; not tried here.

## Reference
Freire, A. L., Barreto, G. A., Veloso, M., & Varela, A. T. (2009). Short-term memory mechanisms in neural network
learning of robot navigation tasks: a case study. LARS 2009. DOI: 10.1109/LARS.2009.5418323
