"""
============================================================
PROJECT 2: Data Classification Using AI
DecodeLabs Industrial Training Kit | Batch 2026
============================================================
Pipeline  : IPO Framework
Dataset   : Iris Benchmark (150 samples, 3 classes, 4 features)
Algorithm : K-Nearest Neighbors (KNN) — the Proximity Principle
Evaluation: Confusion Matrix + F1-Score (not just accuracy)
============================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("  PROJECT 2 – DATA CLASSIFICATION USING AI (KNN + IRIS)")
print("=" * 60)

# ─────────────────────────────────────────────
# INPUT PHASE: Load & Understand the Dataset
# ─────────────────────────────────────────────
iris = load_iris(as_frame=True)
df   = iris.frame.copy()
df.columns = [c.replace(" (cm)", "").replace(" ", "_") for c in df.columns]

print(f"\n[INFO] Dataset shape  : {df.shape}")
print(f"[INFO] Classes        : {list(iris.target_names)}")
print(f"[INFO] Features       : {list(iris.feature_names)}")
print(f"\n[INFO] First 5 rows:")
print(df.head())
print(f"\n[INFO] Class distribution:\n{df['target'].value_counts().rename({0:'Setosa',1:'Versicolor',2:'Virginica'})}")
print(f"\n[INFO] Statistical summary:\n{df.describe().round(2)}")

# ─────────────────────────────────────────────
# EDA Visualisation
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(18, 10))
fig.suptitle("Project 2 – Iris Dataset EDA", fontsize=18, fontweight='bold')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

colors = ['#e74c3c', '#2980b9', '#27ae60']
class_names = iris.target_names

# (a) Class distribution
ax1 = fig.add_subplot(gs[0, 0])
counts = df['target'].value_counts().sort_index()
ax1.bar(class_names, counts.values, color=colors, edgecolor='white', linewidth=1.5)
ax1.set_title("Class Distribution")
ax1.set_ylabel("Count")
for i, v in enumerate(counts.values):
    ax1.text(i, v + 0.5, str(v), ha='center', fontsize=11, fontweight='bold')

# (b) Petal Length vs Petal Width — best separating features
ax2 = fig.add_subplot(gs[0, 1])
for i, (name, color) in enumerate(zip(class_names, colors)):
    mask = df['target'] == i
    ax2.scatter(df[mask]['petal_length'], df[mask]['petal_width'],
                label=name, color=color, alpha=0.7, s=50)
ax2.set_title("Petal Length vs Width\n(Best Separating Features)")
ax2.set_xlabel("Petal Length (cm)")
ax2.set_ylabel("Petal Width (cm)")
ax2.legend(fontsize=9)

# (c) Sepal Length vs Sepal Width
ax3 = fig.add_subplot(gs[0, 2])
for i, (name, color) in enumerate(zip(class_names, colors)):
    mask = df['target'] == i
    ax3.scatter(df[mask]['sepal_length'], df[mask]['sepal_width'],
                label=name, color=color, alpha=0.7, s=50)
ax3.set_title("Sepal Length vs Width")
ax3.set_xlabel("Sepal Length (cm)")
ax3.set_ylabel("Sepal Width (cm)")
ax3.legend(fontsize=9)

# (d) Feature distributions (violin)
ax4 = fig.add_subplot(gs[1, 0])
feat_data = [df[df['target']==i]['petal_length'].values for i in range(3)]
parts = ax4.violinplot(feat_data, positions=[0, 1, 2], showmedians=True)
for pc, color in zip(parts['bodies'], colors):
    pc.set_facecolor(color)
    pc.set_alpha(0.7)
ax4.set_title("Petal Length Distribution by Class")
ax4.set_xticks([0, 1, 2])
ax4.set_xticklabels(class_names)
ax4.set_ylabel("Petal Length (cm)")

# (e) Correlation heatmap
ax5 = fig.add_subplot(gs[1, 1])
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', ax=ax5,
            linewidths=0.5, annot_kws={"size": 9})
ax5.set_title("Feature Correlation")

# (f) Pairwise feature importance bar
ax6 = fig.add_subplot(gs[1, 2])
feature_names = ['Sepal L', 'Sepal W', 'Petal L', 'Petal W']
# Rough separability: std of class means / overall std
separability = []
for col in ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']:
    class_means = [df[df['target'] == i][col].mean() for i in range(3)]
    separability.append(np.std(class_means) / df[col].std())
ax6.barh(feature_names, separability, color='#8e44ad', edgecolor='white')
ax6.set_title("Feature Separability Score")
ax6.set_xlabel("Class Mean Spread / Overall Std")

plt.savefig("/home/claude/project2_eda.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n[INFO] EDA plot saved → project2_eda.png")

# ─────────────────────────────────────────────
# PROCESS PHASE: Gatekeeper Rule — Feature Scaling
# ─────────────────────────────────────────────
X = df.drop('target', axis=1).values
y = df['target'].values

# Structural Integrity: The Split (80/20 + shuffle)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y, shuffle=True)

print(f"\n[INFO] Training samples : {X_train.shape[0]}")
print(f"[INFO] Testing samples  : {X_test.shape[0]}")

# StandardScaler: Mean=0, Variance=1
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# TUNING: Finding Optimal K (The Elbow Method)
# ─────────────────────────────────────────────
k_range   = range(1, 21)
train_err = []
test_err  = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_s, y_train)
    train_err.append(1 - knn.score(X_train_s, y_train))
    test_err.append(1 - knn.score(X_test_s, y_test))

optimal_k = k_range[test_err.index(min(test_err))]
print(f"\n[INFO] Optimal K found: {optimal_k}")

# ─────────────────────────────────────────────
# FINAL MODEL: KNN with Optimal K
# ─────────────────────────────────────────────
model = KNeighborsClassifier(n_neighbors=optimal_k)
model.fit(X_train_s, y_train)
predictions = model.predict(X_test_s)
probabilities = model.predict_proba(X_test_s)

# ─────────────────────────────────────────────
# OUTPUT PHASE: Evaluation
# ─────────────────────────────────────────────
acc  = accuracy_score(y_test, predictions)
prec = precision_score(y_test, predictions, average='weighted')
rec  = recall_score(y_test, predictions, average='weighted')
f1   = f1_score(y_test, predictions, average='weighted')

print(f"\n{'='*50}")
print(f"  MODEL EVALUATION REPORT (K={optimal_k})")
print(f"{'='*50}")
print(f"  Accuracy  : {acc:.4f} ({acc*100:.1f}%)")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1-Score  : {f1:.4f}")
print(f"\n  Full Classification Report:")
print(classification_report(y_test, predictions, target_names=class_names))

# ─────────────────────────────────────────────
# VISUALISATION: Confusion Matrix + Elbow + Decision Boundary
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(18, 5))
fig.suptitle("Project 2 – KNN Model Evaluation", fontsize=16, fontweight='bold')
gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

# Confusion Matrix
ax1 = fig.add_subplot(gs[0, 0])
cm = confusion_matrix(y_test, predictions)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=class_names, yticklabels=class_names,
            linewidths=0.5, cbar=True)
ax1.set_title(f"Confusion Matrix (K={optimal_k})\nAccuracy: {acc*100:.1f}%")
ax1.set_ylabel("Actual Class")
ax1.set_xlabel("Predicted Class")

# Elbow Curve
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(list(k_range), train_err, 'o-', color='#2980b9', label='Train Error', linewidth=2)
ax2.plot(list(k_range), test_err,  's-', color='#e74c3c', label='Test Error',  linewidth=2)
ax2.axvline(x=optimal_k, color='#27ae60', linestyle='--', linewidth=1.8, label=f'Optimal K={optimal_k}')
ax2.set_title("Elbow Curve: Choosing K")
ax2.set_xlabel("K Value")
ax2.set_ylabel("Error Rate")
ax2.legend()
ax2.grid(True, alpha=0.3)

# Decision Boundary (2D projection: Petal Length vs Petal Width)
ax3 = fig.add_subplot(gs[0, 2])
# Retrain on 2 features for visualisation
knn_2d = KNeighborsClassifier(n_neighbors=optimal_k)
X_2d = X_test_s[:, 2:]   # petal length, petal width (best separators)
X_train_2d = X_train_s[:, 2:]
knn_2d.fit(X_train_2d, y_train)

h = 0.02
x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)
ax3.contourf(xx, yy, Z, alpha=0.25, cmap='RdYlGn')
for i, (name, color) in enumerate(zip(class_names, colors)):
    mask = y_test == i
    ax3.scatter(X_2d[mask, 0], X_2d[mask, 1], label=name, color=color, s=60, edgecolors='white')
ax3.set_title(f"Decision Boundary (2D)\nPetal Length vs Width")
ax3.set_xlabel("Petal Length (scaled)")
ax3.set_ylabel("Petal Width (scaled)")
ax3.legend(fontsize=8)

plt.tight_layout()
plt.savefig("/home/claude/project2_results.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n[INFO] Results plot saved → project2_results.png")

# ─────────────────────────────────────────────
# LIVE PREDICTION DEMO
# ─────────────────────────────────────────────
print("\n[DEMO] Predicting on 3 new flower samples:")
sample_flowers = [
    [5.1, 3.5, 1.4, 0.2],   # Likely Setosa
    [6.0, 2.7, 5.1, 1.6],   # Likely Versicolor
    [6.9, 3.1, 5.4, 2.1],   # Likely Virginica
]
sample_scaled = scaler.transform(sample_flowers)
sample_preds  = model.predict(sample_scaled)
sample_proba  = model.predict_proba(sample_scaled)

for i, (flower, pred, proba) in enumerate(zip(sample_flowers, sample_preds, sample_proba)):
    print(f"  Flower {i+1}: {flower} → Predicted: {class_names[pred]} "
          f"(Confidence: {max(proba)*100:.1f}%)")

print(f"\n[DONE] Project 2 complete. Model F1-Score: {f1:.4f}\n")
