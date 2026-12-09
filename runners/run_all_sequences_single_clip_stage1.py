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
    BASE_DIR
    / "inference"
    / "inference_virtual_composite_sequences_single_clip_stage1.py"
)

EVALUATE_SCRIPT = (
    BASE_DIR / "evaluate" / "evaluate_composite_two_stage_error_analysis.py"
)
CONFUSION_SCRIPT = BASE_DIR / "metrics" / "confusion_matrix.py"
ERROR_ANALYSIS_SCRIPT = BASE_DIR / "error_analysis" / "global_error_analysis_ai.py"
GLOBAL_CONFUSION_SCRIPT = BASE_DIR / "metrics" / "global_confusion_matrix.py"
GLOBAL_F1_SCRIPT = BASE_DIR / "metrics" / "global_clip_level_f1_score.py"

# Parametri condivisi dagli script della pipeline
PROMPT_STAGE1_ID = 17
PROMPT_STAGE2_ID = 11
PROMPT_MODEL = "qwen"
EVALUATION_TYPE = "sequences_video_ai"
PIPELINE_MODE = "single_clip_stage1"

# Sequenze da elaborare
SEQUENCE_IDS = [f"{i:02d}" for i in range(1, 11)]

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
        CONFUSION_SCRIPT,
        ERROR_ANALYSIS_SCRIPT,
        GLOBAL_CONFUSION_SCRIPT,
    ]

    if RUN_GLOBAL_F1:
        scripts.append(GLOBAL_F1_SCRIPT)

    missing = [str(path) for path in scripts if not path.exists()]

    if missing:
        raise FileNotFoundError("File mancanti:\n" + "\n".join(missing))


def replace_string_assignment(source, variable_name, value):
    """
    Sostituisce la prima assegnazione globale di una stringa nel file sorgente destinato alla copia temporanea.
    """
    pattern = re.compile(
        rf"^(?P<prefix>{re.escape(variable_name)}\s*=\s*)"
        rf'(?P<quote>["\'])(?P<value>.*?)(?P=quote)\s*$',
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
    """Sostituisce la prima assegnazione globale di un valore intero."""
    pattern = re.compile(
        rf"^(?P<prefix>{re.escape(variable_name)}\s*=\s*)" rf"\d+\s*$",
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
    variable_name,
    value,
    label,
    extra_replacements=None,
    extra_int_replacements=None,
    extra_all_int_replacements=None,
):
    """Esegue una copia temporanea dello script con i parametri richiesti
    e la elimina al termine dell'esecuzione.
    """
    print(f"\n{label}")
    print(f"Script: {script_path.name}")
    print(f"{variable_name} = {value}", flush=True)

    if extra_replacements:
        for extra_variable, extra_value in extra_replacements.items():
            print(f"{extra_variable} = {extra_value}", flush=True)
    # Configurazione del file sorgente
    source = script_path.read_text(encoding="utf-8")

    source = replace_string_assignment(
        source,
        variable_name,
        value,
    )

    if extra_replacements:
        for extra_variable, extra_value in extra_replacements.items():
            source = replace_string_assignment(
                source,
                extra_variable,
                extra_value,
            )
    if extra_int_replacements:
        for extra_variable, extra_value in extra_int_replacements.items():
            source = replace_int_assignment(
                source,
                extra_variable,
                extra_value,
            )
    if extra_all_int_replacements:
        for extra_variable, extra_value in extra_all_int_replacements.items():
            source = replace_all_int_assignments(
                source,
                extra_variable,
                extra_value,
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

        # Evita che plt.show() blocchi la pipeline.
        # I PNG vengono comunque salvati dagli script.
        env.setdefault("MPLBACKEND", "Agg")

        result = subprocess.run(
            [sys.executable, str(temp_path)],
            cwd=BASE_DIR,
            env=env,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"{script_path.name} terminato con codice " f"{result.returncode}"
            )

    # Rimozione della copia temporanea
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except FileNotFoundError:
                pass


def run_normal_script(script_path, label):
    """Esegue uno script senza modificarne i parametri."""

    print(f"\n{label}")
    print(f"Script: {script_path.name}", flush=True)

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=BASE_DIR,
        env=env,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{script_path.name} terminato con codice " f"{result.returncode}"
        )


def handle_error(sequence_id, stage, exc):
    """Gestisce gli errori secondo la configurazione della pipeline."""

    print(f"\nErrore nella sequenza {sequence_id} - Fase: {stage}")
    print(exc, flush=True)

    if STOP_ON_ERROR:
        raise exc


# Esecuzione della pipeline


def main():
    check_scripts()

    print("\nEsecuzione della pipeline single clip Stage 1")
    print(f"Sequenze da elaborare: {len(SEQUENCE_IDS)}")
    print(f"Prompt model: {PROMPT_MODEL}")
    print(f"Prompts: {PROMPT_STAGE1_ID} + {PROMPT_STAGE2_ID}")

    completed_inference = []
    completed_evaluate = []
    completed_confusion = []

    # Fase 1: inferenza delle sequenze
    print("\nFase 1: inferenza delle sequenze", flush=True)

    for sequence_id in SEQUENCE_IDS:

        try:
            run_modified_script(
                INFERENCE_SCRIPT,
                "SEQUENCE_ID",
                sequence_id,
                f"[INFERENCE] Sequenza {sequence_id}",
                extra_replacements={
                    "PROMPT_MODEL": PROMPT_MODEL,
                },
                extra_int_replacements={
                    "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
                    "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
                },
            )

            completed_inference.append(sequence_id)

        except Exception as exc:
            handle_error(
                sequence_id,
                "inference",
                exc,
            )

    # Selezione delle sequenze con inferenza completata
    sequences_for_evaluation = completed_inference[:]

    # Fase 2: valutazione delle sequenze
    print("\nFase 2: valutazione delle sequenze", flush=True)

    for sequence_id in sequences_for_evaluation:

        try:
            run_modified_script(
                EVALUATE_SCRIPT,
                "SEQUENCE_ID",
                sequence_id,
                f"[EVALUATE] Sequenza {sequence_id}",
                extra_replacements={
                    "PROMPT_MODEL": PROMPT_MODEL,
                    "PIPELINE_MODE": PIPELINE_MODE,
                },
                extra_all_int_replacements={
                    "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
                    "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
                },
            )

            completed_evaluate.append(sequence_id)

        except Exception as exc:
            handle_error(
                sequence_id,
                "evaluate",
                exc,
            )

    # Selezione delle sequenze con valutazione completata
    sequences_for_confusion = completed_evaluate[:]

    # Fase 3: confusion matrix delle sequenze
    print("\nFase 3: confusion matrix delle sequenze", flush=True)

    for sequence_id in sequences_for_confusion:

        try:
            run_modified_script(
                CONFUSION_SCRIPT,
                "SEQUENCE_ID",
                sequence_id,
                f"[CONFUSION MATRIX] Sequenza {sequence_id}",
                extra_replacements={
                    "PROMPT_MODEL": PROMPT_MODEL,
                },
                extra_int_replacements={
                    "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
                    "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
                },
            )

            completed_confusion.append(sequence_id)

        except Exception as exc:
            handle_error(
                sequence_id,
                "confusion_matrix",
                exc,
            )

    # Verifica del completamento delle valutazioni

    if len(completed_evaluate) != len(SEQUENCE_IDS):

        missing = [
            sequence_id
            for sequence_id in SEQUENCE_IDS
            if sequence_id not in completed_evaluate
        ]

        raise RuntimeError(
            "Non tutte le evaluate sono state completate. "
            "Le metriche globali non vengono eseguite, "
            "per evitare risultati calcolati su un dataset "
            "incompleto.\n"
            f"Sequenze mancanti: {missing}"
        )

    # Fase 4: analisi globale degli errori
    print("\nFase 4: analisi globale degli errori", flush=True)

    run_modified_script(
        ERROR_ANALYSIS_SCRIPT,
        "PROMPT_MODEL",
        PROMPT_MODEL,
        "GLOBAL ERROR ANALYSIS",
        extra_int_replacements={
            "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
            "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
        },
    )

    # Fase 5: confusion matrix globale
    print("\nFase 5: confusion matrix globale", flush=True)

    run_modified_script(
        GLOBAL_CONFUSION_SCRIPT,
        "PROMPT_MODEL",
        PROMPT_MODEL,
        "GLOBAL CONFUSION MATRIX",
        extra_int_replacements={
            "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
            "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
        },
    )

    # Fase 6: calcolo del F1 score globale

    if RUN_GLOBAL_F1:
        print("\nFase 6: calcolo del F1 score globale", flush=True)

        run_modified_script(
            GLOBAL_F1_SCRIPT,
            "EVALUATION_TYPE",
            EVALUATION_TYPE,
            "GLOBAL CLIP-LEVEL F1 SCORE",
            extra_replacements={
                "PROMPT_MODEL": PROMPT_MODEL,
            },
            extra_all_int_replacements={
                "PROMPT_STAGE1_ID": PROMPT_STAGE1_ID,
                "PROMPT_STAGE2_ID": PROMPT_STAGE2_ID,
            },
        )

    # Riepilogo dei risultati

    print("\nPipeline completata.")
    print(f"Inferenze completate: {len(completed_inference)} / {len(SEQUENCE_IDS)}")
    print(f"Valutazioni completate: {len(completed_evaluate)} / {len(SEQUENCE_IDS)}")
    print(
        f"Confusion matrix generate: {len(completed_confusion)} / {len(SEQUENCE_IDS)}"
    )
    print(f"Sequenze elaborate: {completed_inference}")
    print(f"Sequenze valutate: {completed_evaluate}")
    print(f"Sequenze con confusion matrix: {completed_confusion}")


if __name__ == "__main__":
    main()
