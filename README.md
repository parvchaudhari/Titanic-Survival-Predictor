# 🚢 Titanic Survival Prediction

A Machine Learning classification project that predicts whether a passenger survived the Titanic disaster based on passenger attributes using the Titanic dataset from Kaggle.

This project explores two approaches to building a Machine Learning workflow:
1. **Without Pipeline:** Performing preprocessing, feature transformation, and model training manually.
2. **With Pipeline:** Integrating preprocessing and model training using Scikit-learn's `Pipeline` and `ColumnTransformer`.

The objective is not only to build a predictive model but also to understand how preprocessing workflows can be structured, automated, and made more reliable using Scikit-learn.

## 🎯 Project Objectives

- Understand and perform Exploratory Data Analysis (EDA).
- Handle missing values using appropriate imputation strategies.
- Perform categorical feature encoding.
- Understand the importance of Train-Test Split and avoiding data leakage.
- Implement a Decision Tree classification model.
- Compare manual preprocessing with an automated Pipeline-based approach.
- Understand how Scikit-learn Pipelines simplify Machine Learning workflows.

## 📊 Dataset

**Source:** [Kaggle - Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data)

The dataset contains passenger information, with `Survived` as the target variable.

**Target Variable:**
- `0` – Did not survive
- `1` – Survived

**Features used:**

| Feature | Description |
|---|---|
| Pclass | Passenger class |
| Sex | Gender of passenger |
| Age | Age of passenger |
| SibSp | Number of siblings/spouses aboard |
| Parch | Number of parents/children aboard |
| Fare | Ticket fare |
| Embarked | Port of embarkation |

Unnecessary columns such as PassengerId, Name, Ticket, and Cabin were excluded from the selected feature set.

## ⚙️ Technical Implementation

### 1. Exploratory Data Analysis
- Inspected dataset structure and data types.
- Identified missing values.
- Examined feature distributions and relationships with survival.
- Selected relevant features for model development.

### 2. Data Preprocessing

**Missing Value Imputation**

- `Age`: Missing values handled using `SimpleImputer(strategy='median')`.
- `Embarked`: Missing values handled using `SimpleImputer(strategy='most_frequent')`.

**Categorical Encoding**

Used `OneHotEncoder` to convert categorical features into numerical representations.

Configured `handle_unknown='ignore'` to handle previously unseen categories during transformation.

### 3. Model Development

Implemented `DecisionTreeClassifier()` from Scikit-learn for binary classification.

The dataset was divided into training and testing sets using `train_test_split()`.

### 4. Two Different Implementations

**Approach A: Without Pipeline**

Implemented preprocessing and model training as separate steps.

This involved manually:
- Fitting imputers on training data.
- Transforming training and testing data separately.
- Applying categorical encoding.
- Maintaining consistency between training and testing transformations.
- Passing the processed data to the classifier.

This approach helped understand the individual preprocessing operations and the additional effort required to manage them manually.

**Approach B: With Pipeline**

Used Scikit-learn's `Pipeline` and `ColumnTransformer` to combine preprocessing and model training into a structured workflow.

Key components:
- `Pipeline`
- `ColumnTransformer`
- `SimpleImputer`
- `OneHotEncoder`
- `DecisionTreeClassifier`

The Pipeline automates sequential transformations and ensures that the same fitted preprocessing operations are applied during prediction.

## 📈 Model Performance

| Model | Accuracy |
|---|---:|
| DecisionTreeClassifier | **78%** |

The reported accuracy score is 0.78 (78%).

The project focuses on understanding the complete ML workflow rather than solely optimizing predictive accuracy.

## 🛠️ Tech Stack

- **Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Environment:** Jupyter Notebook
- **Version Control:** Git & GitHub

## 📁 Repository Structure

```text
titanic-survival-predictor/
│
├── models-with-pipeline/
├── models-without-pipeline/
│
├── predict-survival-with-pipeline.ipynb
├── predict-survival-without-pipeline.ipynb
│
├── titanic-model-with-pipeline.ipynb
├── titanic-model-without-pipeline.ipynb
│
├── train.csv
├── .gitignore
└── README.md
```

## 🚀 Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/parvchaudhari/titanic-survival-predictor.git
```

**2. Navigate to the project directory**

```bash
cd titanic-survival-predictor
```

**3. Install the required libraries**

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

**4. Launch Jupyter Notebook**

```bash
jupyter notebook
```

Open the notebooks to explore the implementations with and without Pipelines.

## 📚 Key Learnings

Through this project, I gained practical experience with:

- Data cleaning and missing value treatment.
- Feature selection and categorical encoding.
- Training and evaluating classification models.
- Understanding data leakage and the importance of fitting preprocessing transformations only on training data.
- Building modular preprocessing workflows using `ColumnTransformer`.
- Automating preprocessing and prediction using Scikit-learn `Pipeline`.
- Understanding the practical advantages of Pipelines in maintaining consistency and reducing manual effort.

## 🔮 Future Improvements

- Experiment with Random Forest, Logistic Regression, and other classification algorithms.
- Perform hyperparameter tuning using `GridSearchCV` or `RandomizedSearchCV`.
- Evaluate models using Precision, Recall, F1-score, and Confusion Matrix.
- Perform feature importance analysis.
- Improve predictive performance through feature engineering.

---

**Author:** [Parv Chaudhari](https://github.com/parvchaudhari)

**GitHub Repository:** [Titanic Survival Predictor](https://github.com/parvchaudhari/titanic-survival-predictor)
