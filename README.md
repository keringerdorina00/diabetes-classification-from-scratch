# Diabetes Classification: Machine Learning From Scratch

## Project Overview

This project investigates classical machine learning methods for diabetes classification using the Pima Indians Diabetes Dataset.

The main objective is to implement, evaluate, and compare five classification algorithms from scratch, without relying on pre-built machine learning classifiers.

The project combines mathematical modeling, probability theory, statistical analysis, linear algebra, and distance-based learning to investigate the effectiveness of different classification approaches.

## Key Features

- Exploratory data analysis (EDA)
- Missing value detection and imputation
- Statistical feature analysis
- Manual train-test splitting
- Feature standardization from scratch
- Implementation of five classification algorithms using NumPy
- Correlation-based feature weighting
- Hyperparameter analysis
- Manual calculation of evaluation metrics
- Decision boundary visualization
- Covariance matrix analysis
- Comparative model evaluation

## Dataset

The project uses the Pima Indians Diabetes Dataset.

| Dataset characteristic | Value |
|---|---:|
| Total observations | 768 |
| Input features | 8 |
| Target variables | 1 |
| Training samples | 615 |
| Test samples | 153 |
| Positive class | 34.9% |
| Negative class | 65.1% |

### Input Features

- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- Body Mass Index (BMI)
- Diabetes Pedigree Function
- Age

### Target Variable

`Outcome`

- 0: No diabetes
- 1: Diabetes

## Data Preprocessing

The preprocessing workflow includes:

- Duplicate detection
- Missing value analysis
- Identification of physiologically invalid zero values
- Class-specific median imputation
- Feature distribution analysis
- Pearson correlation analysis
- Manual 80/20 train-test split
- Z-score standardization using training-set statistics

The current imputation strategy uses outcome labels before splitting the dataset. This introduces target leakage and is identified as a limitation of the experimental design.

## Classification Algorithms

All five classifiers were implemented from scratch using NumPy.

### 1. Gaussian Naive Bayes

A probabilistic classifier based on Bayes' theorem and Gaussian class-conditional distributions.

Implementation includes:

- Class prior probability estimation
- Class-specific feature means and variances
- Gaussian log-likelihood computation
- Posterior score calculation
- Maximum posterior classification

### 2. Quadratic Discriminant Analysis (QDA)

A probabilistic classifier that models each class using a multivariate Gaussian distribution with a separate covariance matrix.

Implementation includes:

- Class-specific mean vectors
- Covariance matrix estimation
- Multivariate Gaussian log-likelihood
- Quadratic decision boundaries
- Class-specific covariance analysis

Unlike Gaussian Naive Bayes, QDA accounts for dependencies between features.

### 3. K-Nearest Neighbors (KNN)

A non-parametric classification algorithm based on local relationships in the feature space.

Implementation includes:

- Euclidean distance calculation
- Nearest-neighbor selection
- Majority voting
- Hyperparameter analysis for k values between 1 and 30

Selected number of neighbors: k = 14.

### 4. Distance-Weighted KNN

An extension of standard KNN that assigns greater voting influence to closer neighbors.

The weight of each neighbor is calculated using:

$$w_i = \frac{1}{d_i + \varepsilon}$$

where d represents the Euclidean distance and epsilon prevents division by zero.

Selected number of neighbors: k = 20.

### 5. Feature-Weighted KNN

An extension of KNN that incorporates feature relevance directly into the distance calculation.

The weighted Euclidean distance is defined as:

$$d(x,x') = \sqrt{\sum_{j=1}^{p} w_j(x_j-x'_j)^2}$$

Feature weights are derived from Pearson correlations with the target variable using training data and normalized to sum to one.

This approach allows more informative features to contribute more strongly to neighbor selection.

Selected number of neighbors: k = 3.

## Feature Importance

The following feature weights were obtained using Pearson correlation analysis:

| Feature | Weight |
|---|---:|
| Glucose | 0.217 |
| Insulin | 0.165 |
| BMI | 0.137 |
| Skin Thickness | 0.130 |
| Age | 0.104 |
| Pregnancies | 0.097 |
| Blood Pressure | 0.076 |
| Diabetes Pedigree Function | 0.074 |

Glucose, Insulin, and BMI received the highest weights in the feature-weighted distance function.

## Experimental Results

All five classifiers were evaluated on the same data split.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Gaussian Naive Bayes | 76.47% | 66.67% | 69.09% | 67.86% |
| QDA | 79.08% | 71.70% | 69.09% | 70.37% |
| KNN (k=14) | 83.66% | 81.25% | 70.91% | 75.73% |
| Distance-Weighted KNN (k=20) | 84.31% | 79.25% | 76.36% | 77.78% |
| Feature-Weighted KNN (k=3) | 84.31% | 76.27% | 81.82% | 78.95% |

These are exploratory experimental results rather than unbiased estimates of generalization performance, due to the preprocessing and hyperparameter selection limitations described below.

## Best Observed Model

Feature-Weighted KNN achieved the highest observed recall and F1-score among the evaluated classifiers.

- Accuracy: 84.31%
- Precision: 76.27%
- Recall: 81.82%
- F1-score: 78.95%
- Number of neighbors: 3

Compared with Gaussian Naive Bayes:

- Accuracy increased by 7.84 percentage points.
- Recall increased by 12.73 percentage points.
- F1-score increased by 11.09 percentage points.
- False negatives decreased from 17 to 10.

## Key Findings

- Distance-based classifiers achieved higher observed accuracy than the probabilistic classifiers.
- QDA improved upon Gaussian Naive Bayes by accounting for class-specific covariance structures.
- Distance weighting improved recall and F1-score compared with standard KNN, at the cost of slightly lower precision.
- Feature weighting achieved the highest observed recall and F1-score.
- Feature relevance plays an important role in distance-based classification.
- The Gaussian independence assumption is only partially satisfied by the dataset.

## Visualizations

The notebook includes:

- Feature distribution histograms
- Boxplots
- Pearson correlation heatmaps
- Class distribution analysis
- Confusion matrices
- Two-dimensional decision boundaries
- Class-specific covariance matrices
- Hyperparameter performance curves
- Comparative model performance charts

## Mathematical Foundations

The project demonstrates the practical application of:

- Bayes' theorem
- Gaussian probability distributions
- Multivariate statistics
- Covariance matrices
- Linear algebra
- Euclidean geometry
- Weighted distance metrics
- Pearson correlation
- Statistical parameter estimation
- Classification performance metrics

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebook
- Google Colab
- LaTeX

The classification algorithms and evaluation metrics are implemented manually rather than using pre-built Scikit-learn classifiers.

## Running the Project

1. Open the Jupyter Notebook in Google Colab or Jupyter.
2. Install the required dependencies.
3. Load the Pima Indians Diabetes Dataset.
4. Execute the notebook cells sequentially.

Required dependencies:

    pip install numpy pandas matplotlib seaborn

The notebook currently loads the dataset from a GitHub-hosted CSV file.

## Project Report

A detailed academic report accompanies the notebook:

[Diabetes Classification Report](Diabetes_Report.pdf)

The report contains mathematical derivations, implementation methodology, experimental results, visualizations, and comparative analysis of all five classifiers.

## Limitations

- The dataset contains only 768 observations.
- The dataset has an imbalanced class distribution.
- Evaluation is based on a single train-test split.
- Class-specific imputation uses target labels before the train-test split, introducing target leakage.
- KNN hyperparameters were selected using test-set accuracy, introducing evaluation bias.
- The models have not been externally or clinically validated.

This project is intended for academic and educational purposes and is not a clinical diagnostic tool.

## Future Work

- Replace target-dependent imputation with training-only preprocessing.
- Introduce a separate validation set or nested cross-validation.
- Evaluate the final models on an untouched test set.
- Investigate combined distance and feature weighting.
- Explore mutual information-based feature weighting.
- Evaluate class imbalance handling techniques.
- Compare the implemented algorithms with SVM and Random Forest.
- Validate the models on independent datasets.

## References

1. Dudani, S. A. (1976). The Distance-Weighted k-Nearest-Neighbor Rule. IEEE Transactions on Systems, Man, and Cybernetics.

2. Wettschereck, D., Aha, D. W., & Mohri, T. (1997). A Review and Empirical Evaluation of Feature Weighting Methods for a Class of Lazy Learning Algorithms. Artificial Intelligence Review.

3. Smith, J. W., et al. (1988). Using the ADAP Learning Algorithm to Forecast the Onset of Diabetes Mellitus.

## Author

Dorina Keringer

MSc Data Science Student

Faculty of Sciences, University of Novi Sad

Pattern Recognition and Machine Learning Project

June 2026

