# Project 2: Data Classification Using AI (KNN + Iris Dataset)
DecodeLabs Industrial Training | Project 2

A supervised machine learning classification pipeline utilizing the **K-Nearest Neighbors (KNN)** algorithm on the classic Iris benchmark dataset (150 samples, 3 classes, 4 features) to predict flower species based on physical measurements.

## Pipeline Details
- **Input & EDA**: Analyzes class distributions, feature correlations, and conducts pairwise feature scatter/violin plots.
- **Preprocessing (Feature Scaling)**: Uses `StandardScaler` to normalize features (Mean=0, Variance=1) to ensure the distance calculations in KNN are not biased.
- **Model Selection & Tuning**: Employs the **Elbow Method** (testing $K=1$ to $K=20$) to find the optimal neighbor parameter $K$ that minimizes testing error.
- **Evaluation**: Evaluates using a Confusion Matrix, Weighted Precision, Recall, and F1-Score.

## Tech Stack
- **Python 3.x**
- **Libraries**: `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`

## Visualizations Generated
- `project2_eda.png`: Contains distribution plots, scatter plots, violin plots, and correlation heatmaps.
- `project2_results.png`: Visualizes the Choosing K error elbow curve, Decision Boundaries in 2D space, and the final Confusion Matrix.

## How to Run
```bash
python project2_classification.py
```
