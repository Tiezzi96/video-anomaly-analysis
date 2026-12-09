import os
import json
import matplotlib.pyplot as plt
from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support,
    classification_report,
)

# Configurazione

# Tipo di valutazione: large_video_dataset o sequences_video_ai
EVALUATION_TYPE = "sequences_video_ai"
PROMPT_MODEL = "qwen"

# Classi di pericolo
VALID_DANGER_LEVELS = {0, 1, 2}
LABELS = [0, 1, 2]
CLASS_NAMES = ["NONE", "WARNING", "DANGER"]


# Gestione dei percorsi per l'esecuzione diretta e tramite runner
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_DIR = (
    os.path.dirname(SCRIPT_DIR)
    if os.path.basename(SCRIPT_DIR).lower() == "metrics"
    else SCRIPT_DIR
)


# Percorsi dei risultati

if EVALUATION_TYPE == "large_video_dataset":

    PROMPT_STAGE1_ID = 12
    PROMPT_STAGE2_ID = 13

    RESULTS_DIR = os.path.join(
        BASE_DIR,
        "large_video_evaluation",
        PROMPT_MODEL,
        f"prompt_{PROMPT_STAGE1_ID}_{PROMPT_STAGE2_ID}",
    )

    comparison_files = sorted(
        [name for name in os.listdir(RESULTS_DIR) if name.endswith("_comparison.json")]
    )

    ITEM_NAME = "clip"

elif EVALUATION_TYPE == "sequences_video_ai":

    PROMPT_STAGE1_ID = 16
    PROMPT_STAGE2_ID = 11

    BASE_OUTPUT_DIR = os.environ.get(
        "PIPELINE_OUTPUT_DIR", os.path.join(BASE_DIR, "composite_video_output")
    )

    RESULTS_DIR = os.path.join(
        BASE_OUTPUT_DIR,
        "virtual",
        "results",
        PROMPT_MODEL,
        f"prompt_{PROMPT_STAGE1_ID}_{PROMPT_STAGE2_ID}",
    )

    comparison_files = sorted(
        [
            name
            for name in os.listdir(RESULTS_DIR)
            if name.startswith("composite_ai_video_")
            and name.endswith("_comparison.json")
        ]
    )

    ITEM_NAME = "segment"

else:

    raise ValueError(
        "EVALUATION_TYPE deve essere "
        "'large_video_dataset' oppure "
        "'sequences_video_ai'."
    )


if not os.path.isdir(RESULTS_DIR):
    raise FileNotFoundError(f"Cartella risultati non trovata:\n{RESULTS_DIR}")

if not comparison_files:
    raise FileNotFoundError(f"Nessun comparison.json trovato in:\n{RESULTS_DIR}")

# Percorsi di output

OUTPUT_DIR = os.path.join(RESULTS_DIR, "f1_metrics")
os.makedirs(OUTPUT_DIR, exist_ok=True)

METRICS_PATH = os.path.join(OUTPUT_DIR, "global_clip_level_f1_scores.json")
PLOT_PATH = os.path.join(OUTPUT_DIR, "global_clip_level_f1_scores.png")


# Caricamento delle ground truth e delle predizioni

y_true_global = []
y_pred_global = []
tests = []


for filename in comparison_files:
    path = os.path.join(RESULTS_DIR, filename)

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    current_true = data.get("y_true", [])
    current_pred = data.get("y_pred", [])

    # Validazione dei dati

    if not current_true:
        raise ValueError(f"Nessun y_true disponibile in:\n{filename}")

    if len(current_true) != len(current_pred):
        raise ValueError(f"y_true e y_pred hanno dimensioni diverse in:\n{filename}")

    if not all(value in VALID_DANGER_LEVELS for value in current_true):
        raise ValueError(
            f"y_true contiene label non valide in {filename}: {current_true}"
        )

    if not all(value in VALID_DANGER_LEVELS for value in current_pred):
        raise ValueError(
            f"y_pred contiene label non valide in {filename}: {current_pred}"
        )

    # Aggregazione dei risultati

    test_id = str(data.get("video", data.get("video_id", filename)))

    y_true_global.extend(current_true)
    y_pred_global.extend(current_pred)

    tests.append(
        {
            "test_id": test_id,
            "comparison_file": filename,
            "number_of_items": len(current_true),
            "y_true": current_true,
            "y_pred": current_pred,
        }
    )


# Calcolo delle metriche F1

precision, recall, f1_per_class, support = precision_recall_fscore_support(
    y_true_global, y_pred_global, labels=LABELS, zero_division=0
)

macro_f1 = f1_score(
    y_true_global, y_pred_global, labels=LABELS, average="macro", zero_division=0
)

weighted_f1 = f1_score(
    y_true_global, y_pred_global, labels=LABELS, average="weighted", zero_division=0
)

micro_f1 = f1_score(
    y_true_global, y_pred_global, labels=LABELS, average="micro", zero_division=0
)

report = classification_report(
    y_true_global,
    y_pred_global,
    labels=LABELS,
    target_names=CLASS_NAMES,
    zero_division=0,
    output_dict=True,
)


# Riepilogo dei risultati
print("\nGlobal clip-level F1 score")
print(f"Evaluation type: {EVALUATION_TYPE}")
print(f"Prompt model: {PROMPT_MODEL}")
print(f"Prompts: {PROMPT_STAGE1_ID} + {PROMPT_STAGE2_ID}")
print(f"Test utilizzati: {len(tests)}")
print(f"{ITEM_NAME.capitalize()} totali: {len(y_true_global)}")

print(f"\ny_true globale = {y_true_global}")
print(f"y_pred globale = {y_pred_global}")

print("\nF1 per classe:")

for label, name, value, p, r, s in zip(
    LABELS, CLASS_NAMES, f1_per_class, precision, recall, support
):
    print(
        f"{label} - {name}: "
        f"F1={value:.4f}, "
        f"Precision={p:.4f}, "
        f"Recall={r:.4f}, "
        f"Support={int(s)}"
    )

print(f"\nMacro F1: " f"{macro_f1:.4f}")
print(f"Weighted F1: " f"{weighted_f1:.4f}")
print(f"Micro F1: " f"{micro_f1:.4f}")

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
    "evaluation_type": EVALUATION_TYPE,
    "prompt_model": PROMPT_MODEL,
    "prompt_stage1_id": PROMPT_STAGE1_ID,
    "prompt_stage2_id": PROMPT_STAGE2_ID,
    "number_of_tests": len(tests),
    "number_of_items": len(y_true_global),
    "item_type": ITEM_NAME,
    "labels": LABELS,
    "class_names": CLASS_NAMES,
    "y_true": y_true_global,
    "y_pred": y_pred_global,
    "per_class": per_class,
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "micro_f1": float(micro_f1),
    "classification_report": report,
    "tests": tests,
}

# Salvataggio delle metriche
with open(METRICS_PATH, "w", encoding="utf-8") as f:
    json.dump(metrics_data, f, indent=4, ensure_ascii=False)


# Visualizzazione del F1 score per classe

plot_labels = ["0 - NONE", "1 - WARNING", "2 - DANGER"]

plt.figure(figsize=(8, 5))
plt.bar(plot_labels, f1_per_class)
plt.ylim(0, 1)
plt.ylabel("F1 Score")

plt.title(
    f"Global Clip-Level F1 Score per Class\n"
    f"{PROMPT_MODEL.upper()} "
    f"Prompt {PROMPT_STAGE1_ID}"
)

plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(PLOT_PATH, dpi=300, bbox_inches="tight")

plt.show()
plt.close()


print(f"\nMetriche F1 salvate in:\n" f"{METRICS_PATH}")
print(f"\nGrafico F1 salvato in:\n" f"{PLOT_PATH}")
