# Predict Breast Cancer

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![R](https://img.shields.io/badge/R-276DC3?style=flat-square&logo=r&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

Machine learning classification and exploratory data analysis project for breast cancer diagnosis (`data.csv`), comparing classical supervised learning models and dimensionality reduction pipelines across **Python** and **R**.

> Originally developed as a Software Engineering Special Topics research project (*Topic #18: Classification Algorithms and Applications*, IT-K59, advised by M.Sc. Tran Phong Nha — team: Huynh Trong Nhan, Nguyen Anh Tuan, Nguyen Quang Phuoc, Dinh Huu Thanh Nguyen).

---

## Classification Pipeline

```mermaid
flowchart LR
    A["Dataset (data.csv)"] --> B["Exploratory Data Analysis (EDA.Rmd / Jupyter_Notebook.ipynb)"]
    B --> C["Dimensionality Reduction (PCA+RF.ipynb / LDA)"]
    C --> D["Python Classifiers (DT, KNN, NB, RF, SVM)"]
    B --> E["R Models (Random Forest & Neural Network)"]
    D --> F["Evaluation & Breast Cancer Prediction"]
    E --> F
```

---

## Repository Structure

```text
Predict_Breast_Cancer/
├── Python_Models/
│   ├── Decision_Tree.ipynb
│   ├── K_Nearest_Neighbor.ipynb
│   ├── Naives_Bayes.ipynb
│   ├── Random_Forest.ipynb
│   ├── Super_Vector_Machine.ipynb
│   └── data.csv
├── Analysis_Problem_By_R (Random Forest)/
│   ├── EDA.Rmd
│   ├── EDA.html
│   ├── Models.r
│   ├── Breast_cancer_data.csv
│   └── data.csv
├── Analysis_Problem_R (Neural Network)/
│   └── Neural_Network/
├── Document_For_Member/
├── Jupyter_Notebook.ipynb
├── PCA+RF.ipynb
├── data.csv
├── PCA_And_LDA.docx
├── Report_final_For_Submit.docx
└── Data Science Journey.pptx
```

---

## Getting Started

### Python Notebooks

1. Ensure Python 3, Jupyter, `pandas`, `numpy`, and `scikit-learn` are installed.
2. Open any notebook in `Python_Models/` or `PCA+RF.ipynb` / `Jupyter_Notebook.ipynb` from the repository root so relative references to `data.csv` resolve cleanly.

### R Analysis

1. Open `Analysis_Problem_By_R (Random Forest)/Analysis_Problem_By_R.Rproj` in RStudio.
2. Inspect `EDA.Rmd` (or the pre-rendered `EDA.html`) for exploratory analysis and run `Models.r` for Random Forest modeling, or explore `Analysis_Problem_R (Neural Network)/`.
