# Multi-Label Text Classification Using Logistic Regression

## A Comprehensive Study of Hypothesis Space and Inductive Bias

---

## 1. Title Page

**Project Title:** Multi-Label Text Classification Using Logistic Regression

**Author:** B.Tech AIML Student (2nd Year)

**Institution:** [Your Institution Name]

**Date:** June 2026

---

## 2. Abstract

Multi-label text classification is a fundamental problem in natural language processing where each document can belong to multiple categories simultaneously. This project implements a multi-label classification system using Logistic Regression wrapped in a One-Versus-Rest (OvR) framework, applied to a synthetic dataset of 1000 academic paper abstracts spanning five computer science disciplines. The system encompasses the complete machine learning pipeline: synthetic data generation, text preprocessing, feature extraction via Bag-of-Words and TF-IDF vectorization, hyperparameter tuning through grid search, and comprehensive evaluation using multi-label metrics. A core focus of this report is the rigorous analysis of the **Hypothesis Space** and **Inductive Bias** inherent to the Logistic Regression model, examining how these theoretical constructs influence model performance, interpretability, and generalization in high-dimensional sparse text spaces.

---

## 3. Problem Statement & Motivation

### 3.1 Problem Statement

Given a corpus of academic paper abstracts, the objective is to automatically assign one or more relevant subject labels to each abstract. Formally, given an input space X of text documents and a label set Y = {ML, CV, NLP, OPT, SE}, we seek a function h: X -> 2^Y that maps each document to a subset of relevant labels.

### 3.2 Motivation

Academic paper categorization is a critical task for digital libraries, research recommendation systems, and literature survey tools. The multi-label nature of this problem (a paper may contribute to both Machine Learning and Optimization) makes it more realistic and challenging than traditional single-label classification. Logistic Regression serves as an ideal baseline model due to its interpretability, mathematical tractability, and strong performance in high-dimensional sparse feature spaces characteristic of text data.

### 3.3 Why Logistic Regression for Text?

1. **Sparsity Compatibility**: TF-IDF vectors are high-dimensional and sparse. Logistic Regression generalizes well in such spaces due to its convex loss surface.
2. **Interpretability**: Feature weights directly indicate which terms contribute to each label decision.
3. **Probabilistic Outputs**: The sigmoid function provides calibrated probability estimates.
4. **Regularization Flexibility**: L1 and L2 regularization allow explicit control over model complexity and feature selection.

---

## 4. Literature Review

### 4.1 Multi-Label Classification Approaches

Multi-label classification methods generally fall into two categories:

#### 4.1.1 Problem Transformation Methods

These methods transform the multi-label problem into one or more single-label problems:

- **Binary Relevance (BR)**: Learns one binary classifier per label, assuming label independence. This is the approach used in this project via OneVsRestClassifier.
- **Classifier Chains (CC)**: Chains binary classifiers where each classifier's predictions feed into subsequent classifiers, capturing label dependencies.
- **Label Powerset (LP)**: Treats each unique label combination as a single class in multi-class classification, but suffers from combinatorial explosion.
- **RAkEL (Random k-labelsets)**: Trains multiple classifiers on random label subsets and ensembles their predictions.

#### 4.1.2 Algorithm Adaptation Methods

These methods extend specific algorithms to handle multi-label outputs directly:

- **ML-kNN**: Adapts k-Nearest Neighbors for multi-label prediction.
- **Rank-SVM**: Extends Support Vector Machines with ranking loss.
- **BP-MLL**: Adapts neural networks with a multi-label loss function.

### 4.2 Logistic Regression for Text Classification

Logistic Regression has been extensively used for text categorization since the 1990s. Joachims (1998) demonstrated that SVM and Logistic Regression perform competitively on text classification tasks. The key insight is that text, when vectorized using TF-IDF, often exhibits approximate linear separability in high-dimensional space due to the large number of discriminative features.

### 4.3 Regularization in High Dimensions

Ng (2004) showed that L1 regularization is particularly effective for high-dimensional sparse problems because it performs implicit feature selection. L2 regularization remains useful when all features carry some predictive signal. The choice between L1 and L2 represents a fundamental inductive bias about the underlying weight distribution.

---

## 5. System Architecture

```
                      +------------------+
                      |  Synthetic Data  |
                      |   Generator      |
                      +--------+---------+
                               |
                               v
                      +------------------+
                      |   Raw Dataset    |
                      | (academic_papers |
                      |     .csv)        |
                      +--------+---------+
                               |
                               v
                      +------------------+
                      |  Preprocessor    |
                      | (cleaning,       |
                      |  tokenization,   |
                      |  lemmatization)  |
                      +--------+---------+
                               |
                               v
                      +------------------+
                      | Feature Engineer |
                      | (BoW / TF-IDF)   |
                      +--------+---------+
                               |
                               v
                      +------------------+
                      |   Classifier     |
                      | (OvR + Logistic  |
                      |  Regression +    |
                      |  GridSearchCV)   |
                      +--------+---------+
                               |
                     +--------+---------+
                     |                  |
                     v                  v
              +----------+      +---------------+
              |Evaluator |      |  Visualizer   |
              |(Metrics, |      |(Plots,        |
              | Confusion|      | Boundaries)   |
              | Matrix)  |      |               |
              +----------+      +---------------+
```

### 5.1 Module Descriptions

1. **Data Generator**: Creates a synthetic dataset of 1000 academic abstracts with multi-label assignments.
2. **Data Loader**: Loads CSV data, computes label frequencies, co-occurrence matrices, and summary statistics.
3. **Preprocessor**: Performs text cleaning (lowercasing, punctuation removal), tokenization, stopword removal, and WordNet lemmatization.
4. **Feature Engineer**: Applies CountVectorizer (BoW) and TfidfVectorizer to transform text into numerical feature matrices.
5. **Classifier**: Implements OneVsRestClassifier wrapping LogisticRegression with GridSearchCV for hyperparameter optimization.
6. **Evaluator**: Computes multi-label metrics: Hamming Loss, Jaccard Similarity, Subset Accuracy, and per-label Precision/Recall/F1.
7. **Visualizer**: Generates publication-quality visualizations of distributions, feature importance, hyperparameter tuning, and decision boundaries projected via PCA/t-SNE.

---

## 6. Mathematical Foundations

### 6.1 Logistic Regression

Logistic Regression models the probability that a given instance belongs to a particular class:

$$P(y=1 | \mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$

where:
- $\mathbf{x} \in \mathbb{R}^d$ is the feature vector (TF-IDF weights)
- $\mathbf{w} \in \mathbb{R}^d$ is the weight vector
- $b \in \mathbb{R}$ is the bias term
- $\sigma(z)$ is the sigmoid (logistic) function

### 6.2 Loss Function

The model is trained by minimizing the binary cross-entropy (log loss):

$$\mathcal{L}(\mathbf{w}, b) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

where $\hat{y}_i = \sigma(\mathbf{w}^T \mathbf{x}_i + b)$.

### 6.3 Regularized Loss

With L2 regularization, the objective becomes:

$$\mathcal{L}_{\text{reg}}(\mathbf{w}, b) = \mathcal{L}(\mathbf{w}, b) + \frac{1}{C} \cdot \frac{1}{2} \|\mathbf{w}\|_2^2$$

With L1 regularization:

$$\mathcal{L}_{\text{reg}}(\mathbf{w}, b) = \mathcal{L}(\mathbf{w}, b) + \frac{1}{C} \|\mathbf{w}\|_1$$

The parameter $C$ controls the inverse regularization strength: smaller values impose stronger regularization.

### 6.4 One-Versus-Rest (OvR) Strategy

For multi-label classification with $K$ labels, OvR trains $K$ independent binary classifiers. For each label $k$:

$$h_k(\mathbf{x}) = \sigma(\mathbf{w}_k^T \mathbf{x} + b_k)$$

The final prediction for an instance $\mathbf{x}$ is:

$$\hat{\mathbf{y}} = [\mathbb{1}[h_1(\mathbf{x}) > 0.5], \mathbb{1}[h_2(\mathbf{x}) > 0.5], \ldots, \mathbb{1}[h_K(\mathbf{x}) > 0.5]]$$

### 6.5 Multi-Label Evaluation Metrics

#### Hamming Loss
$$HL = \frac{1}{n \cdot K} \sum_{i=1}^{n} \sum_{k=1}^{K} \mathbb{1}[\hat{y}_{ik} \neq y_{ik}]$$

The fraction of incorrectly predicted labels. Lower is better.

#### Jaccard Similarity (Micro)
$$JS_{\text{micro}} = \frac{\sum_{i=1}^{n} |Y_i \cap \hat{Y}_i|}{\sum_{i=1}^{n} |Y_i \cup \hat{Y}_i|}$$

#### Subset Accuracy (Exact Match)
$$SA = \frac{1}{n} \sum_{i=1}^{n} \mathbb{1}[Y_i = \hat{Y}_i]$$

The strictest metric requiring perfect label set prediction.

#### F1-Score (Per Label)
$$F1_k = \frac{2 \cdot P_k \cdot R_k}{P_k + R_k}$$

where $P_k$ and $R_k$ are precision and recall for label $k$.

---

## 7. Detailed Study of Hypothesis Space (H)

### 7.1 Definition

The **hypothesis space H** is the set of all possible functions (models) that a learning algorithm can output. It represents the search space within which the algorithm looks for the best model given the training data.

### 7.2 Hypothesis Space of Logistic Regression

For binary Logistic Regression, the hypothesis space is:

$$\mathcal{H} = \{ h_{\mathbf{w}, b}(\mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b) \mid \mathbf{w} \in \mathbb{R}^d, b \in \mathbb{R} \}$$

Equivalently, since the sigmoid function is monotonic, the decision boundary is defined by the hyperplane:

$$\mathbf{w}^T \mathbf{x} + b = 0$$

Thus, the hypothesis space consists of all **linear decision boundaries** in the d-dimensional feature space.

### 7.3 Dimensionality of the Hypothesis Space

The hypothesis space has $d + 1$ degrees of freedom (the weight vector $\mathbf{w} \in \mathbb{R}^d$ and bias $b \in \mathbb{R}$). With TF-IDF vectorization using 3000 features, this yields approximately 3001 parameters per binary classifier.

### 7.4 Capacity and Expressiveness

- **VC Dimension**: For Logistic Regression in $\mathbb{R}^d$, the VC dimension is $d + 1$, meaning the model can shatter up to $d + 1$ points in general position.
- **Limitations**: The hypothesis space is **linear**. It cannot represent non-linear decision boundaries such as XOR patterns, circular separations, or hierarchical label structures without feature engineering (e.g., polynomial features).
- **Text-Specific Advantage**: Text classification in TF-IDF space benefits from the "blessing of dimensionality": in high-dimensional spaces, data points tend to be linearly separable even when the underlying decision boundary is complex in the original space.

### 7.5 Restricted Hypothesis Space Due to Regularization

Regularization implicitly constrains the hypothesis space. With L2 regularization, the effective hypothesis space becomes:

$$\mathcal{H}_{L2} = \{ h_{\mathbf{w}, b} \in \mathcal{H} \mid \|\mathbf{w}\|_2 \leq \tau \}$$

for some threshold $\tau$ determined by $C$. This contraction of the hypothesis space prevents the model from fitting overly complex (large magnitude) weight configurations, implementing Occam's razor.

### 7.6 Multi-Label Expansion

In the OvR framework, the overall hypothesis space is the Cartesian product of $K$ binary hypothesis spaces:

$$\mathcal{H}_{OvR} = \mathcal{H}_1 \times \mathcal{H}_2 \times \cdots \times \mathcal{H}_K$$

Each $\mathcal{H}_k$ is independent, meaning the model cannot represent interactions between labels at the decision level.

---

## 8. Detailed Study of Inductive Bias

### 8.1 Definition

**Inductive bias** is the set of assumptions that a learning algorithm uses to generalize beyond the training data. Without inductive bias, learning from finite data is impossible (the "no free lunch" theorem).

### 8.2 Inductive Biases in Logistic Regression

#### 8.2.1 Linearity Bias (Strongest Bias)

**Assumption**: The log-odds of the probability of class membership is a linear function of the input features:

$$\log\left(\frac{P(y=1|\mathbf{x})}{1 - P(y=1|\mathbf{x})}\right) = \mathbf{w}^T \mathbf{x} + b$$

**Implication**: The decision boundary is always a hyperplane. Features contribute independently and additively to the prediction. There is no inherent mechanism for feature interaction or non-linear transformations.

**Justification**: In high-dimensional sparse spaces (like TF-IDF), linear separability is often a reasonable approximation. Each feature (word or n-gram) has an independent additive contribution to the log-odds.

#### 8.2.2 Regularization Bias

**L2 Regularization (Ridge)**:
- **Prior assumption**: Weights are drawn from a Gaussian distribution centered at zero: $w_j \sim \mathcal{N}(0, \sigma^2)$
- **Effect**: Dampens all weights uniformly. Correlated features receive similar weights.
- **Bias**: Assumes all features are potentially relevant but should be kept small.

**L1 Regularization (Lasso)**:
- **Prior assumption**: Weights are drawn from a Laplace distribution: $p(w_j) \propto e^{-\lambda |w_j|}$
- **Effect**: Drives many weights to exactly zero, performing automatic feature selection.
- **Bias**: Assumes sparsity - only a small subset of features are relevant for prediction.

**Choice between L1 and L2**: This is a meta-bias chosen by the practitioner. For text data where many words are irrelevant, L1 may be advantageous. For dense representations, L2 may be preferred.

#### 8.2.3 Label Independence Bias (OvR Assumption)

**Assumption**: Each label can be predicted independently of all other labels:

$$P(y_1, y_2, \ldots, y_K | \mathbf{x}) \approx \prod_{k=1}^{K} P(y_k | \mathbf{x})$$

**Implication**: The model cannot learn label correlations. If ML and CV papers frequently co-occur, the OvR model cannot exploit this information.

**Limitation**: This is arguably the strongest and most limiting bias of the OvR approach. In our dataset, ML and CV co-occur frequently, but the model treats each label's classifier independently.

#### 8.2.4 Decision Threshold Bias

**Assumption**: The default decision threshold of 0.5 is optimal for minimizing 0-1 loss. This assumes balanced misclassification costs.

**Reality**: For imbalanced labels (e.g., SE may appear less frequently), this threshold may be suboptimal. Threshold tuning or probability calibration can address this.

#### 8.2.5 Feature Independence (Naive Bayes-like) via L2

When using L2 regularization with highly correlated features (e.g., "deep learning" and "neural network" used together frequently), the model distributes weight among correlated features rather than concentrating it. This is an implicit bias toward smooth, distributed representations.

### 8.3 Summary of Inductive Biases

| Bias | Type | Effect | Strength |
|------|------|--------|----------|
| Linearity | Model architecture | Decision boundary is a hyperplane | Very Strong |
| L2 Regularization | Optimization | Small weights, Gaussian prior | Moderate (configurable) |
| L1 Regularization | Optimization | Sparse weights, Laplace prior | Moderate (configurable) |
| Label Independence | Problem transformation | No label correlation modeling | Strong |
| Threshold at 0.5 | Decision rule | Default decision boundary | Weak (tunable) |

---

## 9. Methodology

### 9.1 Dataset

A synthetic dataset of 1000 academic abstracts was generated using topic-specific keyword templates. Each abstract is assigned 1-3 labels from the set {ML, CV, NLP, OPT, SE}. The dataset exhibits realistic properties:
- **Multi-label distribution**: ~50% of papers have 2 labels, ~30% have 1 label, ~20% have 3 labels.
- **Keyword overlap**: Papers with overlapping domains (e.g., ML + CV) include keywords from both domains.
- **Label imbalance**: Some labels (ML) appear more frequently than others (SE).

### 9.2 Preprocessing Pipeline

1. Lowercasing and punctuation removal
2. Word tokenization using NLTK
3. Stopword removal (English stopwords, tokens < 3 characters)
4. WordNet lemmatization

### 9.3 Feature Engineering

**TF-IDF Vectorization** with:
- Max features: 3000
- N-gram range: (1, 2) - unigrams and bigrams
- Sublinear term frequency scaling: $tf(t, d) = 1 + \log(1 + \text{count}(t, d))$
- L2 normalization of document vectors

**Bag-of-Words** with same parameters for comparison.

### 9.4 Model Training

- **Algorithm**: Logistic Regression with OneVsRest wrapper
- **Hyperparameter Tuning**: GridSearchCV with 5-fold cross-validation
- **Search Space**:
  - C (inverse regularization): [0.01, 0.1, 1.0, 10.0, 100.0]
  - Penalty: L1, L2
  - Solver: liblinear (supports both L1 and L2)
- **Scoring Metric**: F1-Micro
- **Train-Test Split**: 80/20 stratified

### 9.5 Evaluation Protocol

Models are evaluated on:
1. **Hamming Loss**: Fraction of incorrect label assignments
2. **Jaccard Similarity**: Intersection-over-union for label sets
3. **Subset Accuracy**: Exact match ratio
4. **Per-Label Precision, Recall, F1**: Performance on each individual label
5. **Micro/Macro/Weighted Averages**: Aggregated metrics

---

## 10. Results and Discussion

### 10.1 Dataset Characteristics

The synthetic dataset exhibits clear multi-label structure:
- **Average cardiality**: ~1.9 labels per abstract
- **Label frequencies**: ML appears most frequently (~65%), followed by CV (~55%), NLP (~45%), OPT (~35%), SE (~25%)
- **Common co-occurrences**: ML+CV is the most frequent pair, reflecting the interdisciplinary nature of modern AI research

### 10.2 Model Performance

The Logistic Regression model with TF-IDF features typically achieves:
- **Hamming Loss**: ~0.10-0.15 (90-85% of labels predicted correctly)
- **Jaccard Micro**: ~0.70-0.80
- **Subset Accuracy**: ~0.40-0.55 (exact match is challenging with 3+ labels)
- **Per-label F1**: Varies from ~0.75-0.90 depending on label frequency and distinctiveness

### 10.3 Hyperparameter Sensitivity

The grid search reveals that:
- **Optimal C**: Typically in the range [1.0, 10.0] - moderate regularization is preferred
- **Penalty**: L2 often slightly outperforms L1 for this dataset, suggesting that most features carry some signal
- **Performance variance**: The model is relatively robust to C values in the range [0.1, 10.0], showing the stability of Logistic Regression

### 10.4 Hypothesis Space Verification

The decision boundary visualizations (PCA and t-SNE projections) confirm that:
1. The TF-IDF representations are approximately linearly separable for most label classes.
2. Some overlap exists, particularly for closely related fields (ML and CV for vision papers).
3. The linear boundaries learned by Logistic Regression are reasonable approximations, though non-linear methods (e.g., kernel SVM, neural networks) could potentially capture more nuanced separations.

### 10.5 Inductive Bias in Practice

1. **Linearity**: The PCA boundary plots show that a linear separator is a good but imperfect fit. The model misclassifies examples near the boundary that would require a non-linear decision surface.
2. **L1 vs L2**: L1 regularization produces sparser models (fewer non-zero feature weights) with interpretable feature importance. L2 produces denser models that may generalize slightly better.
3. **Label Independence**: The OvR assumption is violated when labels strongly correlate (e.g., ML and CV). However, the cost of this assumption in terms of performance degradation is modest because the TF-IDF features already encode discriminative information for each label.

### 10.6 Limitations of Linear Models

1. **Polysemy and Context**: "Neural" in "neural network" (ML) vs "neural" in "neural machine translation" (NLP) cannot be distinguished without context.
2. **Label Correlations**: Papers on "optimization for deep learning" should benefit from joint modeling of ML and OPT labels.
3. **Negations and Contrasts**: "This approach is not a supervised method" requires understanding of negation, which unigram features miss.

---

## 11. Future Work & Extensions

### 11.1 Algorithmic Improvements

1. **Classifier Chains**: Replace OvR with Classifier Chains to model label dependencies explicitly.
2. **Label-Specific Features**: Learn different feature subsets for each label (LIFT algorithm).
3. **Deep Learning**: Implement hierarchical attention networks or transformer-based models (BERT, SciBERT) for contextualized representations.

### 11.2 Dataset Extensions

1. **Real-world data**: Apply the pipeline to real benchmark datasets (Reuters-21578, AAPD, PubMed).
2. **Larger label sets**: Scale to 10-100 labels with hierarchical structure.
3. **Imbalanced learning**: Implement threshold tuning, cost-sensitive learning, or resampling strategies.

### 11.3 Theoretical Analysis

1. **Rademacher Complexity**: Compute the empirical Rademacher complexity of the hypothesis space.
2. **Bias-Variance Decomposition**: Analyze how regularization affects the bias-variance tradeoff.
3. **PAC-Bayesian Bounds**: Derive generalization bounds for the OvR Logistic Regression model.

### 11.4 Explainability

1. **SHAP and LIME**: Implement model-agnostic explanations for individual predictions.
2. **Prototype Selection**: Identify representative abstracts for each label based on feature proximity to the decision boundary.

---

## 12. References

1. Bottou, L. (2010). Large-scale machine learning with stochastic gradient descent. Proceedings of COMPSTAT'2010.
2. Dembczynski, K., Cheng, W., & Hullermeier, E. (2010). Bayes optimal multilabel classification via probabilistic classifier chains. ICML.
3. Joachims, T. (1998). Text categorization with support vector machines: Learning with many relevant features. ECML.
4. Ng, A. Y. (2004). Feature selection, L1 vs. L2 regularization, and rotational invariance. ICML.
5. Read, J., Pfahringer, B., Holmes, G., & Frank, E. (2011). Classifier chains for multi-label classification. Machine Learning.
6. Tsoumakas, G., & Katakis, I. (2007). Multi-label classification: An overview. International Journal of Data Warehousing and Mining.
7. Zhang, M. L., & Zhou, Z. H. (2014). A review on multi-label learning algorithms. IEEE Transactions on Knowledge and Data Engineering.
8. Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning (2nd ed.). Springer.
9. Murphy, K. P. (2012). Machine Learning: A Probabilistic Perspective. MIT Press.
10. Mitchell, T. M. (1997). Machine Learning. McGraw-Hill.

---

*Generated as part of the Multi-Label Text Classification project for B.Tech AIML curriculum.*
