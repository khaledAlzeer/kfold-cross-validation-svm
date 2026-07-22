# K-Fold Cross Validation in Python — Improve Machine Learning Model Performance

This project demonstrates how to reliably evaluate a Machine Learning model using **k-Fold Cross Validation**. The example is built around a **Kernel SVM (RBF)** classifier trained on the `Social_Network_Ads.csv` dataset.

## Why k-Fold Cross Validation?

A single train/test split can give a misleading picture of a model's real performance, since the result depends heavily on how the data happened to be split. **k-Fold Cross Validation** solves this by splitting the training data into `k` folds, training/testing the model `k` times (each time with a different fold held out), and averaging the results. This gives a much more robust estimate of model performance, along with a standard deviation that shows how stable the model is across different subsets of data.

## What this notebook covers

1. **Importing the libraries** — numpy, matplotlib, pandas
2. **Importing the dataset** — loading and splitting features/target
3. **Splitting the dataset** — into Training set and Test set
4. **Feature Scaling** — standardizing features for SVM
5. **Training a Kernel SVM model** — using the RBF kernel
6. **Confusion Matrix & Accuracy** — evaluating on the Test set
7. **Applying k-Fold Cross Validation** — getting a robust performance estimate (mean & standard deviation)
8. **Visualizing results** — plotting the decision boundary on both Training and Test sets

## Tech Stack

- Python 3
- NumPy
- Pandas
- Matplotlib
- Scikit-learn (`train_test_split`, `StandardScaler`, `SVC`, `cross_val_score`, `confusion_matrix`, `accuracy_score`)

## Dataset

`Social_Network_Ads.csv` — contains user information (Age, Estimated Salary) and whether they purchased a product (Purchased: 0 or 1).

## How to run

1. Clone the repository:
   ```bash
    git clone https://github.com/khaledAlzeer/kfold-cross-validation-svm.git
    cd kfold-cross-validation-svm
   ```
2. Install the requirements:
   ```bash
   pip install numpy pandas matplotlib scikit-learn
   ```
3. Open the notebook in Jupyter or Google Colab and run all cells.

## Results

- The model is evaluated with **10-fold cross validation**, reporting both mean accuracy and standard deviation for a robust performance estimate.
- Decision boundaries are visualized for both the Training and Test sets to inspect how well the model generalizes.

## Key Takeaway

Evaluating a model on a single test split isn't enough to trust its performance. **k-Fold Cross Validation** provides a much more reliable estimate of how the model will perform on unseen data, by testing it across multiple different subsets of the training data.

## License

This project is open-source and available under the MIT License.
