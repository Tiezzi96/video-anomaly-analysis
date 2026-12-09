import os
import re
import sys
import tempfile
import subprocess
from pathlib import Path

# Configurazione
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT

# Parametri condivisi dagli script della pipeline
PROMPT_STAGE1_ID = 12
PROMPT_STAGE2_ID = 13
PROMPT_MODEL = "qwen"

PIPELINE_MODE = "two_stage"
EVALUATION_TYPE = "large_video_dataset"

# Abilita il calcolo del F1 score globale
RUN_GLOBAL_F1 = True

# Percorsi degli script della pipeline
INFERENCE_SCRIPT = "inference/inference_large_videos_two_stage.py"
EVALUATE_SCRIPT = "evaluate/evaluate_large_video_two_stage_all_videos.py"
GLOBAL_ERROR_ANALYSIS_SCRIPT = "error_analysis/global_error_analysis_large.py"
SINGLE_CM_SCRIPT = "metrics/confusion_matrix_large_video_all_videos.py"

GLOBAL_CM_SCRIPT = "metrics/global_confusion_matrix_large_video.py"
GLOBAL_F1_SCRIPT = "metrics/global_clip_level_f1_score.py"

# Fasi della pipeline

STEPS = [
    (
        "Fase 1: inferenza dei video",
        PROJECT_ROOT / INFERENCE_SCRIPT,
    ),
    (
        "Fase 2: valutazione dei video",
        PROJECT_ROOT / EVALUATE_SCRIPT,
    ),
    (
        "Fase 3: confusion matrix dei video",
        PROJECT_ROOT / SINGLE_CM_SCRIPT,
    ),
    (
        "Fase 4: confusion matrix globale",
        PROJECT_ROOT / GLOBAL_CM_SCRIPT,
    ),
    (
        "Fase 5: analisi globale degli errori",
        PROJECT_ROOT / GLOBAL_ERROR_ANALYSIS_SCRIPT,
    ),
]

if RUN_GLOBAL_F1:
    STEPS.append(
        (
            "Fase 6: calcolo del F1 score globale",
            PROJECT_ROOT / GLOBAL_F1_SCRIPT,
        )
    )

# Funzioni di supporto


def replace_string_assignment(source, variable_name, value):
    """Sostituisce la prima assegnazione di una stringa
    nel file sorgente destinato alla copia temporanea.
    """
    pattern = re.compile(
        rf"^(?P<prefix>\s*{re.escape(variable_name)}\s*=\s*)"
        rf'(?P<quote>["\'])'
        rf"(?P<value>.*?)"
        rf"(?P=quote)\s*$",
        re.MULTILINE,
    )

    replacement = rf'\g<prefix>"{value}"'

    modified, count = pattern.subn(
        replacement,
        source,
        count=1,
    )

    if count != 1:
        raise RuntimeError(f"Impossibile sostituire {variable_name} nello script.")
    return modified


def replace_int_assignment(source, variable_name, value):
    """Sostituisce la prima assegnazione di un valore intero."""
    pattern = re.compile(
        rf"^(?P<prefix>\s*{re.escape(variable_name)}\s*=\s*)" rf"\d+\s*$",
        re.MULTILINE,
    )

    replacement = rf"\g<prefix>{value}"

    modified, count = pattern.subn(
        replacement,
        source,
        count=1,
    )

    if count != 1:
        raise RuntimeError(f"Impossibile sostituire {variable_name} nello script.")
    return modified


def replace_all_int_assignments(source, variable_name, value):
    """Sostituisce tutte le assegnazioni della variabile intera indicata."""

    pattern = re.compile(
        rf"^(?P<prefix>\s*{re.escape(variable_name)}\s*=\s*)" rf"\d+\s*$",
        re.MULTILINE,
    )

    replacement = rf"\g<prefix>{value}"

    modified, count = pattern.subn(
        replacement,
        source,
    )

    if count < 1:
        raise RuntimeError(f"Impossibile sostituire {variable_name} nello script.")
    return modified


def run_modified_script(
    script_path,
    label,
    string_replacements=None,
    int_replacements=None,
    all_int_replacements=None,
):
    """Esegue una copia temporanea dello script con i parametri richiesti
    e la elimina al termine dell'esecuzione.
    """

    print(f"\n{label}")
    print(f"Script: {script_path.name}", flush=True)

    if string_replacements:
        for variable, value in string_replacements.items():
            print(f"{variable} = {value}", flush=True)

    if int_replacements:
        for variable, value in int_replacements.items():
            print(f"{variable} = {value}", flush=True)

    if all_int_replacements:
        for variable, value in all_int_replacements.items():
            print(f"{variable} = {value}", flush=True)

    # Configurazione del file sorgente
    source = script_path.read_text(encoding="utf-8")

    if string_replacements:

        for variable_name, value in string_replacements.items():

            source = replace_string_assignment(
                source,
                variable_name,
                value,
            )

    if int_replacements:

        for variable_name, value in int_replacements.items():

            source = replace_int_assignment(
                source,
                variable_name,
                value,
            )

    if all_int_replacements:

        for variable_name, value in all_int_replacements.items():

            source = replace_all_int_assignments(
                source,
                variable_name,
                value,
            )

    # Creazione ed esecuzione della copia temporanea
    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".py",
            prefix=f"_runner_{script_path.stem}_",
            dir=BASE_DIR,
            delete=False,
        ) as tmp:

            tmp.write(source)

            temp_path = Path(tmp.name)

        env = os.environ.copy()

        # Evita blocchi causati da plt.show()
        env.setdefault("MPLBACKEND", "Agg")

        result = subprocess.run(
            [sys.executable, str(temp_path)],
            cwd=BASE_DIR,
            env=env,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"{script_path.name} terminato con codice {result.returncode}"
            )
    # Rimozione della copia temporanea
    finally:

        if temp_path is not None:

            try:
                temp_path.unlink()

            except FileNotFoundError:
                pass


def run_script(label, script_path):
    """Configura ed esegue uno script della pipeline."""

    if not script_path.is_file():
        raise FileNotFoundError(f"Script non trovato:\n{script_path}")

    string_replacements = {
        "PROMPT_MODEL": PROMPT_MODEL,
    }

    if script_path == PROJECT_ROOT / EVALUATE_SCRIPT:
        string_replacements["PIPELINE_MODE"] = PIPELINE_MODE

    if script_path in (
        PROJECT_ROOT / GLOBAL_CM_SCRIPT,
        PROJECT_ROOT / GLOBAL_F1_SCRIPT,
    ):
        string_replacements["EVALUATION_TYPE"] = EVALUATION_TYPE

    run_modified_script(
        script_path,
        label,
        string_replacements=string_replacements,
        all_int_replacements={
            "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
            "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
        },
    )


# Esecuzione della pipeline

if __name__ == "__main__":

    print("\nEsecuzione della pipeline large video two stage")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Prompt model: {PROMPT_MODEL}")
    print(f"Prompts: {PROMPT_STAGE1_ID} + {PROMPT_STAGE2_ID}")

    for label, script_path in STEPS:

        try:

            run_script(label, script_path)

        except subprocess.CalledProcessError as error:

            print(f"\nPipeline interrotta durante: {label}")
            print(f"Codice di errore: {error.returncode}")
            sys.exit(error.returncode)

        except Exception as error:

            print(f"\nPipeline interrotta durante: {label}")
            print(error)
            sys.exit(1)

    print("\nPipeline completata.")
