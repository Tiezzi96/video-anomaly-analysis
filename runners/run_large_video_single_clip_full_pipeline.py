import os
import re
import sys
import tempfile
import subprocess
from pathlib import Path

# Configurazione
BASE_DIR = Path(__file__).resolve().parent.parent
# Percorsi degli script della pipeline
INFERENCE_SCRIPT = (
    BASE_DIR / "inference" / "inference_large_videos_single_clip_stage1.py"
)

EVALUATE_SCRIPT = BASE_DIR / "evaluate" / "evaluate_large_video_two_stage_all_videos.py"

SINGLE_CM_SCRIPT = BASE_DIR / "metrics" / "confusion_matrix_large_video_all_videos.py"
GLOBAL_CM_SCRIPT = BASE_DIR / "metrics" / "global_confusion_matrix_large_video.py"
GLOBAL_ERROR_ANALYSIS_SCRIPT = (
    BASE_DIR / "error_analysis" / "global_error_analysis_large.py"
)
GLOBAL_F1_SCRIPT = BASE_DIR / "metrics" / "global_clip_level_f1_score.py"


# Parametri condivisi dagli script della pipeline
PROMPT_STAGE1_ID = 15
PROMPT_STAGE2_ID = 13
PROMPT_MODEL = "qwen"
PIPELINE_MODE = "single_clip_stage1"
EVALUATION_TYPE = "large_video_dataset"

# Abilita il calcolo del F1 score globale
RUN_GLOBAL_F1 = True

# Interrompe la pipeline al primo errore gestito
STOP_ON_ERROR = True

# Funzioni di supporto


def check_scripts():
    """Verifica la presenza degli script richiesti dalla pipeline."""

    scripts = [
        INFERENCE_SCRIPT,
        EVALUATE_SCRIPT,
        SINGLE_CM_SCRIPT,
        GLOBAL_CM_SCRIPT,
        GLOBAL_ERROR_ANALYSIS_SCRIPT,
    ]

    if RUN_GLOBAL_F1:
        scripts.append(GLOBAL_F1_SCRIPT)

    missing = [str(path) for path in scripts if not path.exists()]

    if missing:
        raise FileNotFoundError("File mancanti:\n" + "\n".join(missing))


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


def handle_error(stage, exc):
    """Gestisce gli errori secondo la configurazione della pipeline."""

    print(f"\nErrore durante la fase: {stage}")
    print(exc, flush=True)

    if STOP_ON_ERROR:
        raise exc


# Esecuzione della pipeline


def main():

    check_scripts()

    print("\nEsecuzione della pipeline large video single clip Stage 1")
    print(f"Prompt model: {PROMPT_MODEL}")
    print(f"Prompts: {PROMPT_STAGE1_ID} + {PROMPT_STAGE2_ID}")
    print(f"Evaluation type: {EVALUATION_TYPE}")

    # Fase 1: inferenza dei video

    try:

        run_modified_script(
            INFERENCE_SCRIPT,
            "Fase 1: inferenza dei video",
            string_replacements={
                "PROMPT_MODEL": PROMPT_MODEL,
            },
            int_replacements={
                "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
                "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
            },
        )

    except Exception as exc:

        handle_error("inference", exc)

    # Fase 2: valutazione dei video

    try:

        run_modified_script(
            EVALUATE_SCRIPT,
            "Fase 2: valutazione dei video",
            string_replacements={
                "PROMPT_MODEL": PROMPT_MODEL,
                "PIPELINE_MODE": PIPELINE_MODE,
            },
            all_int_replacements={
                "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
                "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
            },
        )

    except Exception as exc:

        handle_error("evaluate", exc)

    # Fase 3: confusion matrix dei video

    try:

        run_modified_script(
            SINGLE_CM_SCRIPT,
            "Fase 3: confusion matrix dei video",
            string_replacements={
                "PROMPT_MODEL": PROMPT_MODEL,
            },
            int_replacements={
                "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
                "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
            },
        )

    except Exception as exc:

        handle_error("confusion_matrix_single", exc)

    # Fase 4: confusion matrix globale
    try:

        run_modified_script(
            GLOBAL_CM_SCRIPT,
            "Fase 4: confusion matrix globale",
            string_replacements={
                "PROMPT_MODEL": PROMPT_MODEL,
                "EVALUATION_TYPE": EVALUATION_TYPE,
            },
            int_replacements={
                "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
                "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
            },
        )

    except Exception as exc:

        handle_error("global_confusion_matrix", exc)

    # Fase 5: analisi globale degli errori

    try:

        run_modified_script(
            GLOBAL_ERROR_ANALYSIS_SCRIPT,
            "Fase 5: analisi globale degli errori",
            string_replacements={
                "PROMPT_MODEL": PROMPT_MODEL,
            },
            int_replacements={
                "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
                "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
            },
        )

    except Exception as exc:

        handle_error("global_error_analysis", exc)

    # Fase 6: calcolo del F1 score globale

    if RUN_GLOBAL_F1:

        try:

            run_modified_script(
                GLOBAL_F1_SCRIPT,
                "Fase 6: calcolo del F1 score globale",
                string_replacements={
                    "EVALUATION_TYPE": EVALUATION_TYPE,
                    "PROMPT_MODEL": PROMPT_MODEL,
                },
                all_int_replacements={
                    "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
                    "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
                },
            )

        except Exception as exc:

            handle_error("global_f1", exc)

    print("\nPipeline completata.")


if __name__ == "__main__":
    main()
