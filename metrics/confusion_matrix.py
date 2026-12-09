import os
import json

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score

# Gestione dei percorsi per l'esecuzione diretta e tramite runner
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = (
    os.path.dirname(SCRIPT_DIR)
    if os.path.basename(SCRIPT_DIR).lower() == "metrics"
    else SCRIPT_DIR
)

# Configurazione
SEQUENCE_ID = "01"

PROMPT_MODEL = "qwen"
PROMPT_STAGE1_ID = 16
PROMPT_STAGE2_ID = 11

# Percorsi dei risultati
BASE_OUTPUT_DIR = os.environ.get(
    "PIPELINE_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "composite_video_output")
)

RESULTS_DIR = os.path.join(
    BASE_OUTPUT_DIR,
    "virtual",
    "results",
    PROMPT_MODEL,
    f"prompt_{PROMPT_STAGE1_ID}_{PROMPT_STAGE2_ID}",
)


COMPARISON_PATH = os.path.join(
    RESULTS_DIR, f"composite_ai_video_{SEQUENCE_ID}_comparison.json"
)


OUTPUT_PATH = os.path.join(
    RESULTS_DIR, f"composite_ai_video_{SEQUENCE_ID}_confusion_matrix.png"
)

# Caricamento dei risultati della valutazione

if not os.path.exists(COMPARISON_PATH):
    raise FileNotFoundError(f"File non trovato:\n{COMPARISON_PATH}")


with open(COMPARISON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)


y_true = data["y_true"]
y_pred = data["y_pred"]

# Validazione dei dati
VALID_DANGER_LEVELS = {0, 1, 2}

if not all(value in VALID_DANGER_LEVELS for value in y_true):
    raise ValueError(f"y_true contiene label non valide: {y_true}")

if not all(value in VALID_DANGER_LEVELS for value in y_pred):
    raise ValueError(f"y_pred contiene label non valide: {y_pred}")

if not y_true:
    raise ValueError("Nessun elemento disponibile per la confusion matrix.")


if len(y_true) != len(y_pred):
    raise ValueError("y_true e y_pred hanno dimensioni diverse.")


# Calcolo dell'accuracy

print(f"\nConfusion matrix - Sequenza {SEQUENCE_ID}")
print(f"y_true = {y_true}")
print(f"y_pred = {y_pred}")

accuracy = accuracy_score(y_true, y_pred)

print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")


# Calcolo della confusion matrix

labels = [0, 1, 2]

cm = confusion_matrix(y_true, y_pred, labels=labels)

print("\nConfusion Matrix:")
print(cm)


# Visualizzazione della confusion matrix

display_labels = ["0 - NONE", "1 - WARNING", "2 - DANGER"]


disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)

disp.plot(cmap="Oranges", values_format="d")

plt.title(
    f"Clip-Level Danger Confusion Matrix - "
    f"Sequence {SEQUENCE_ID} - Qwen Prompt {PROMPT_STAGE1_ID}"
)

plt.xticks(rotation=45)

plt.tight_layout()


# Salvataggio del grafico

plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")

print(f"\nMatrice salvata in:\n{OUTPUT_PATH}")

plt.show()
