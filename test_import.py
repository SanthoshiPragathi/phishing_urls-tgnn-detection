import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
)

# Load saved arrays with allow_pickle=True
y_true = np.load('y_true.npy', allow_pickle=True)
y_pred = np.load('y_pred.npy', allow_pickle=True)
y_score = np.load('y_scores.npy', allow_pickle=True)

# Encode string labels to integers
le = LabelEncoder()
y_true_num = le.fit_transform(y_true)
y_pred_num = le.transform(y_pred)

# Calculate metrics with numeric labels
acc = accuracy_score(y_true_num, y_pred_num)
prec = precision_score(y_true_num, y_pred_num)
rec = recall_score(y_true_num, y_pred_num)
f1 = f1_score(y_true_num, y_pred_num)

report = classification_report(y_true_num, y_pred_num, target_names=le.classes_)

print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"F1-score: {f1:.4f}")
print("\nClassification Report:\n", report)

# Confusion matrix plot
cm = confusion_matrix(y_true_num, y_pred_num)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix')
plt.show()

# ROC curve plot
fpr, tpr, _ = roc_curve(y_true_num, y_score)
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2,
         label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([-0.01, 1.0])
plt.ylim([0.0, 1.01])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic')
plt.legend(loc='lower right')
plt.show()

# Precision-Recall curve plot
precision, recall, _ = precision_recall_curve(y_true_num, y_score)
plt.figure()
plt.plot(recall, precision, color='blue', lw=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.show()
9