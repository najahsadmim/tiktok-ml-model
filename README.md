# TikTok Content Classification Model

### A Machine Learning Approach to Distinguish Claims from Opinions for Efficient Content Moderation

## Project Overview

This project was completed as part of Google's *The Nuts and Bolts of Machine Learning* course. The goal was to build a machine learning model capable of classifying TikTok videos as either **claims** or **opinions** to support content moderation efforts.

By accurately identifying claim-based content, platforms like TikTok can prioritize moderation workflows and reduce review backlogs.

---

## Dataset

The project uses a synthetic dataset created for educational purposes in collaboration with TikTok.

* **Rows:** 19,383 videos
* **Features:** 12 columns
* **Target Variable:** `claim_status`

  * `claim`
  * `opinion`

### Features include:

* Video duration
* Transcription text
* Verification status
* Author ban status
* View count
* Like count
* Share count
* Download count
* Comment count

---

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

* Examined dataset structure and descriptive statistics
* Investigated missing values and outliers
* Visualized engagement metrics using boxplots

### 2. Feature Engineering

* Created a `text_length` feature from video transcripts
* Encoded categorical variables using one-hot encoding
* Removed irrelevant identifiers (`video_id`, `#`, transcription text)

### 3. Data Splitting

The dataset was split into:

* Training set
* Validation set
* Test set

### 4. Model Development

Two machine learning models were built and evaluated:

#### Random Forest

* Ensemble learning using bagging and decision trees
* Hyperparameter tuning with GridSearchCV

#### XGBoost

* Gradient boosting framework
* Hyperparameter tuning with GridSearchCV

---

## Model Evaluation

Models were evaluated using:

* Precision
* Recall
* F1-score
* Accuracy
* Confusion Matrix
* Classification Report

**Primary optimization metric:** Recall

Recall was prioritized because missing claim videos could allow potentially misleading content to bypass moderation.

---

## Results

### Champion Model: Random Forest

The Random Forest model achieved the best performance:

* Validation Recall: **0.9898**
* Precision: **0.9993**
* Test Accuracy: **~99.6%**

Test set confusion matrix:

| Actual / Predicted | Opinion | Claim |
| ------------------ | ------- | ----- |
| Opinion            | 1894    | 1     |
| Claim              | 16      | 1906  |

The model demonstrated strong generalization with minimal false positives and false negatives.

---

## Feature Importance

The most predictive features were:

1. Video view count
2. Video like count
3. Video share count
4. Video download count
5. Video comment count

Interestingly, creator verification and ban status contributed very little to model performance.

---

## Key Learnings

This project provided hands-on experience with:

* Feature engineering
* Ensemble learning
* Bagging
* Hyperparameter tuning
* Cross-validation
* Model evaluation
* Feature importance analysis

More importantly, it reinforced that machine learning is not just about maximizing accuracy—it's about understanding trade-offs and the real-world consequences of model predictions.

---

## Tech Stack

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* XGBoost
* Jupyter Notebook

---

## Disclaimer

This project uses a synthetic dataset created for educational purposes as part of the Google Data Analytics Certificate program.
