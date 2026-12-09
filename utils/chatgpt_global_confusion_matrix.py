import os
import json

import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    mean_absolute_error,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
)

# Configurazione
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ground truth
y_true = [
    1,
    1,
    1,
    1,
    1,
    2,
    1,
    2,
    0,
    1,
    2,
    2,
    0,
    1,
    2,
    1,
    1,
    2,
    1,
    1,
    2,
    2,
    1,
    1,
    1,
    2,
    1,
    2,
    0,
    2,
    1,
    2,
    1,
    2,
    1,
    0,
    1,
    2,
    1,
    2,
    2,
    1,
    2,
    1,
    1,
    2,
    2,
    1,
    1,
    1,
    2,
    1,
    2,
    2,
    2,
    1,
    1,
    2,
    1,
    0,
    2,
    2,
    2,
    2,
    2,
    1,
    2,
    1,
    2,
    1,
    2,
    2,
    0,
    1,
    2,
    1,
    1,
    1,
    2,
    2,
    1,
    0,
    1,
    1,
    1,
    2,
    2,
    0,
    1,
    1,
    1,
    1,
    1,
    2,
    2,
    2,
    1,
    1,
    2,
    2,
]

# Inserisci qui manualmente le label predette
# y_pred = [0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 1, 0, 0, 0,
#          2, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 0, 0, 0, 0, 2, 2, 1, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0,
#          0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 2, 2, 2, 0, 0, 0, 0]

# Predizioni del modello
y_pred = [
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    2,
    0,
    0,
    1,
    0,
    0,
    0,
    2,
    0,
    0,
    1,
    0,
    1,
    0,
    0,
    0,
    0,
    0,
    1,
    0,
    0,
    0,
    0,
    0,
    2,
    0,
    1,
    0,
    0,
    0,
    1,
    0,
    1,
    1,
    0,
    2,
    0,
    0,
    2,
    2,
    1,
    0,
    0,
    2,
    0,
    2,
    0,
    1,
    0,
    0,
    1,
    1,
    0,
    2,
    2,
    1,
    2,
    1,
    0,
    2,
    0,
    2,
    1,
    1,
    2,
    0,
    0,
    1,
    1,
    0,
    0,
    0,
    1,
    1,
    0,
    0,
    1,
    0,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    1,
    2,
    0,
    1,
    0,
    0,
    1,
    0,
]

# Nome dell'esperimento/modello
EXPERIMENT_NAME = "ChatGPT"

# Percorsi di output

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "manual_confusion_matrix_nuova_3")
os.makedirs(OUTPUT_DIR, exist_ok=True)

GLOBAL_CM_PATH = os.path.join(OUTPUT_DIR, "global_confusion_matrix.png")
NORMALIZED_CM_PATH = os.path.join(OUTPUT_DIR, "global_confusion_matrix_normalized.png")
METRICS_PATH = os.path.join(OUTPUT_DIR, "global_confusion_matrix.json")
PLOT_PATH = os.path.join(OUTPUT_DIR, "global_clip_level_f1_scores.png")

# Validazione dei dati

if not y_true:
    raise ValueError("y_true è vuoto. Inserisci manualmente le label Ground Truth.")

if not y_pred:
    raise ValueError("y_pred è vuoto. Inserisci manualmente le label predette.")

if len(y_true) != len(y_pred):
    raise ValueError(
        f"y_true e y_pred hanno dimensioni diverse: " f"{len(y_true)} vs {len(y_pred)}"
    )

valid_labels = {0, 1, 2}

if not all(value in valid_labels for value in y_true):
    raise ValueError("y_true deve contenere solo valori 0, 1, 2.")

if not all(value in valid_labels for value in y_pred):
    raise ValueError("y_pred deve contenere solo valori 0, 1, 2.")

# Calcolo delle metriche globali

labels = [0, 1, 2]

accuracy = accuracy_score(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)

cm = confusion_matrix(y_true, y_pred, labels=labels)

cm_normalized = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")


# Riepilogo dei risultati

print("\nGlobal confusion matrix")
print(f"Esperimento: {EXPERIMENT_NAME}")
print(f"Numero campioni: {len(y_true)}")

print(f"\ny_true = {y_true}")
print(f"y_pred = {y_pred}")

print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Mean Absolute Error: {mae:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nConfusion Matrix normalizzata:")
print(cm_normalized)


# Salvataggio delle metriche della confusion matrix

metrics_data = {
    "experiment_name": EXPERIMENT_NAME,
    "number_of_samples": len(y_true),
    "y_true": y_true,
    "y_pred": y_pred,
    "accuracy": float(accuracy),
    "mean_absolute_error": float(mae),
    "labels": labels,
    "confusion_matrix": cm.tolist(),
    "confusion_matrix_normalized": cm_normalized.tolist(),
}

with open(METRICS_PATH, "w", encoding="utf-8") as f:
    json.dump(metrics_data, f, indent=4, ensure_ascii=False)


# Visualizzazione della confusion matrix globale
display_labels = [
    "0 - NONE",
    "1 - WARNING",
    "2 - DANGER",
]
LABELS = [0, 1, 2]
CLASS_NAMES = ["NONE", "WARNING", "DANGER"]

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)

disp.plot(cmap="Oranges", values_format="d")
plt.title(f"Global Danger Level Confusion Matrix - {EXPERIMENT_NAME}")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(GLOBAL_CM_PATH, dpi=300, bbox_inches="tight")
plt.close()


# Visualizzazione della confusion matrix normalizzata

disp_normalized = ConfusionMatrixDisplay(
    confusion_matrix=cm_normalized, display_labels=display_labels
)

disp_normalized.plot(cmap="Oranges", values_format=".2f")

plt.title(f"Normalized Global Danger Level Confusion Matrix - {EXPERIMENT_NAME}")

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(NORMALIZED_CM_PATH, dpi=300, bbox_inches="tight")
plt.close()


# File generati
print("\nFile salvati:")
print(GLOBAL_CM_PATH)
print(NORMALIZED_CM_PATH)
print(METRICS_PATH)


# Calcolo delle metriche F1

precision, recall, f1_per_class, support = precision_recall_fscore_support(
    y_true, y_pred, labels=LABELS, zero_division=0
)

macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)

weighted_f1 = f1_score(
    y_true, y_pred, labels=LABELS, average="weighted", zero_division=0
)

micro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="micro", zero_division=0)

report = classification_report(
    y_true,
    y_pred,
    labels=LABELS,
    target_names=CLASS_NAMES,
    zero_division=0,
    output_dict=True,
)


# Riepilogo delle metriche F1

print(f"\nGlobal F1 score - {EXPERIMENT_NAME}")

print(f"\ny_true = {y_true}")
print(f"y_pred = {y_pred}")

print("\nF1 per classe:")

for label, name, value, p, r, s in zip(
    LABELS,
    CLASS_NAMES,
    f1_per_class,
    precision,
    recall,
    support,
):
    print(
        f"{label} - {name}: "
        f"F1={value:.4f}, "
        f"Precision={p:.4f}, "
        f"Recall={r:.4f}, "
        f"Support={int(s)}"
    )

print(f"\nMacro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")
print(f"Micro F1: {micro_f1:.4f}")

# Preparazione delle metriche per l'esportazione

per_class = {}

for label, name, p, r, f1_value, s in zip(
    LABELS, CLASS_NAMES, precision, recall, f1_per_class, support
):
    per_class[str(label)] = {
        "label": name,
        "precision": float(p),
        "recall": float(r),
        "f1_score": float(f1_value),
        "support": int(s),
    }

metrics_data = {
    "experiment_name": EXPERIMENT_NAME,
    "number_of_samples": len(y_true),
    "y_true": y_true,
    "y_pred": y_pred,
    "accuracy": float(accuracy),
    "per_class": per_class,
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "micro_f1": float(micro_f1),
    "mean_absolute_error": float(mae),
    "labels": labels,
    "confusion_matrix": cm.tolist(),
    "confusion_matrix_normalized": cm_normalized.tolist(),
}

# Salvataggio delle metriche

with open(METRICS_PATH, "w", encoding="utf-8") as f:
    json.dump(metrics_data, f, indent=4, ensure_ascii=False)

# Visualizzazione del F1 score per classe
plt.figure(figsize=(8, 5))
plt.bar(display_labels, f1_per_class)
plt.ylim(0, 1)
plt.ylabel("F1 Score")
plt.title(f"ChatGPT F1 Score per Class\n")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(PLOT_PATH, dpi=300, bbox_inches="tight")

plt.show()
plt.close()

print(f"\nGrafico F1 salvato in:\n{PLOT_PATH}")
