"""
Analisi di sequenze virtuali di video AI mediante Holmes-VAU
e un secondo LLM.

Le clip vengono valutate singolarmente nello Stage 1,
mentre lo Stage 2 ricostruisce la timeline complessiva.
"""

import os

import sys

# Gestione dei percorsi per l'esecuzione diretta e tramite runner
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = (
    os.path.dirname(SCRIPT_DIR)
    if os.path.basename(SCRIPT_DIR).lower() == "inference"
    else SCRIPT_DIR
)

# Rende accessibili i moduli del progetto
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import json
import shutil
import torch
import ollama
import re
import cv2

from holmesvau.holmesvau_utils import load_model, generate
from utils.prompts import get_prompt

# Configurazione

AI_VIDEO_DIR = os.path.join(PROJECT_ROOT, "Video Generati AI")
COMPOSITE_DIR = os.environ.get(
    "PIPELINE_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "composite_video_output")
)

VIRTUAL_DIR = os.path.join(COMPOSITE_DIR, "virtual")

SEQUENCES_DIR = os.environ.get(
    "PIPELINE_SEQUENCE_DIR", os.path.join(PROJECT_ROOT, "sequenze AI")
)
SEQUENCE_ID = "01"

SEQUENCE_PATH = os.path.join(SEQUENCES_DIR, f"video_ai_sequence_{SEQUENCE_ID}.txt")


# Secondo LLM
OLLAMA_MODEL = "qwen3.5:9b"
PROMPT_MODEL = "qwen"
PROMPT_STAGE1_ID = 16
PROMPT_STAGE2_ID = 11
TEMPERATURE = 0.0

VALID_DANGER_LEVELS = {0, 1, 2}

# Manifest del composite virtuale
MANIFEST_PATH = os.path.join(
    VIRTUAL_DIR, f"composite_ai_video_{SEQUENCE_ID}_manifest.json"
)


# Cartella risultati
RESULTS_DIR = os.path.join(
    VIRTUAL_DIR,
    "results",
    PROMPT_MODEL,
    f"prompt_{PROMPT_STAGE1_ID}_{PROMPT_STAGE2_ID}",
)

os.makedirs(RESULTS_DIR, exist_ok=True)

RESULTS_PATH = os.path.join(
    RESULTS_DIR, f"composite_ai_video_{SEQUENCE_ID}_results.txt"
)

HOLMES_EXPORT_PATH = os.path.join(
    RESULTS_DIR, f"composite_ai_video_{SEQUENCE_ID}_holmes_reports.txt"
)

EVALUATION_PATH = os.path.join(
    RESULTS_DIR, f"composite_ai_video_{SEQUENCE_ID}_evaluation.json"
)

CLIP_EVALUATIONS_PATH = os.path.join(
    RESULTS_DIR, f"composite_ai_video_{SEQUENCE_ID}_clip_evaluations.txt"
)

# Holmes-VAU
mllm_path = os.path.join(PROJECT_ROOT, "ckpts", "HolmesVAU-2B")
sampler_path = os.path.join(PROJECT_ROOT, "holmesvau", "ATS", "anomaly_scorer.pth")
device = torch.device("cuda:0")

select_frames = 12
dense_sample_freq = 16


# Prompt Holmes-VAU

holmes_prompt = (
    "You are a professional video surveillance analysis software for company security. "
    "The video takes place in a hospital environment. "
    "Provide a detailed security report by describing the full visible scene and any anomaly events observed in it. "
    "Describe the environment, room or area layout when visible, main subjects, all relevant people, "
    "their positions, movements, actions, interactions, and any important changes over time. "
    "Describe visible objects, their locations, their apparent use, and any changes in their position or state. "
    "Include relevant details about entrances, exits, doors, corridors, beds, equipment, furniture, "
    "containers, tools, obstacles, and other scene elements when visible. "
    "Describe how the scene evolves over time, including what is visible at the beginning, "
    "what changes during the clip, and what is visible at the end. "
    "Pay attention to meaningful changes in object state, unusual overall scene conditions, "
    "unusually rapid movement, and spatial relationships that may affect safety. "
    "Do not dismiss an event as normal merely because the people, objects, or actions involved "
    "are common in the environment. "
    "Focus especially on safety-relevant or unusual events, including dangerous objects, blocked access or exits, "
    "fire or smoke, unusual people or animals, abnormal behavior, sudden environmental changes, "
    "people falling or collapsing, physical conflicts, suspicious actions, "
    "people or objects in unexpected places, and situations that may create risk for people or property. "
    "If an anomaly event is visible, explain in detail what happens, where it happens, "
    "who or what is involved, how the event develops over time, and what visible evidence supports considering it anomalous. "
    "If multiple anomaly events are visible, describe each one separately and in temporal order. "
    "If no safety-relevant anomaly is visible, still describe the visible scene, people, objects, actions, "
    "movements, and interactions in sufficient detail, then state that no relevant anomaly is observed. "
    "Do not call the scene normal or mundane if any unusual or safety-relevant event is visible. "
    "Do not infer hidden causes, intentions, identities, or events that are not directly supported by the visible content. "
    "Describe each event only once. "
    "If the same action or scene state appears repeatedly across multiple sampled frames, "
    "summarize it once rather than describing each occurrence separately. "
    "Group visually similar consecutive moments into a single description instead of repeating the same observation. "
    "Do not repeatedly describe the same people, actions, objects, or scene state across similar frames. "
    "When all relevant scene information and events have been described, end the report. "
    "Do not repeat sentences."
)


# Funzioni di supporto
def save_selected_frames(video_path, frame_indices, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {video_path}")

    for order, frame_index in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))

        ok, frame = cap.read()

        if not ok:
            print(
                f"ATTENZIONE: impossibile leggere "
                f"frame {frame_index} da {video_path}"
            )
            continue

        filename = f"selected_{order:02d}_" f"frame_{int(frame_index):06d}.jpg"

        output_path = os.path.join(output_dir, filename)

        cv2.imwrite(output_path, frame)

    cap.release()


def load_video_sequence(sequence_path):
    """Carica un nome video per riga dal file TXT della sequenza."""
    if not os.path.exists(sequence_path):
        raise FileNotFoundError(f"File sequenza non trovato:\n{sequence_path}")

    with open(sequence_path, "r", encoding="utf-8-sig") as file:
        sequence = [
            line.strip()
            for line in file
            if line.strip() and not line.strip().startswith("#")
        ]

    if not sequence:
        raise ValueError(f"La sequenza è vuota:\n{sequence_path}")

    return sequence


def calculate_overall_danger_score(final_report, timeline_phases=None):
    """Calcola l'Overall Danger Score dalle fasi temporali del report."""

    # Utilizzo delle fasi già estratte
    if timeline_phases:

        phases = []

        for phase in timeline_phases:

            start = float(phase["start_time"])

            end = float(phase["end_time"])

            danger = int(phase["danger_level"])

            if end > start and danger in VALID_DANGER_LEVELS:
                phases.append({"start": start, "end": end, "danger": danger})

    # Parsing del report testuale
    else:

        timeline_match = re.search(
            r"Timeline:(.*?)(?:Anomaly Events:|$)",
            final_report,
            re.DOTALL | re.IGNORECASE,
        )

        if not timeline_match:
            return None

        timeline_text = timeline_match.group(1)

        phase_pattern = re.compile(
            r"Phase\s+\d+.*?"
            r"Start:\s*([\d.]+)\s*(?:seconds?)?.*?"
            r"End:\s*([\d.]+)\s*(?:seconds?)?.*?"
            r"Danger Level:\s*(\d)",
            re.DOTALL | re.IGNORECASE,
        )

        phases = []

        for match in phase_pattern.finditer(timeline_text):

            start = float(match.group(1))

            end = float(match.group(2))

            danger = int(match.group(3))

            if end > start and danger in VALID_DANGER_LEVELS:
                phases.append({"start": start, "end": end, "danger": danger})

    # Calcolo dello score
    if not phases:
        return None

    video_start = min(phase["start"] for phase in phases)

    video_end = max(phase["end"] for phase in phases)

    total_duration = video_end - video_start

    if total_duration <= 0:
        return None

    max_danger = max(phase["danger"] for phase in phases)

    # Pericolosità massima
    severity_score = (max_danger / 2.0) * 100.0

    # Esposizione temporale al pericolo
    weighted_exposure = 0.0

    for phase in phases:

        duration = phase["end"] - phase["start"]

        weighted_exposure += duration * (phase["danger"] / 2.0)

    exposure_score = (weighted_exposure / total_duration) * 100.0

    score = round(0.75 * severity_score + 0.25 * exposure_score)

    return max(0, min(100, score))


def extract_timeline_phases(final_report):
    """Estrae le fasi temporali dal report finale, in formato testuale o JSON."""

    phases = []

    # Formato testuale
    timeline_match = re.search(
        r"Timeline:(.*?)(?:Anomaly Events:|Overall Danger Score:|$)",
        final_report,
        re.DOTALL | re.IGNORECASE,
    )

    if timeline_match:

        timeline_text = timeline_match.group(1)

        phase_pattern = re.compile(
            r"Phase\s+\d+.*?"
            r"\**Start\**\s*:\s*([\d.]+)\s*(?:seconds?)?.*?"
            r"\**End\**\s*:\s*([\d.]+)\s*(?:seconds?)?.*?"
            r"\**Assessment\**\s*:\s*"
            r"(NORMAL|ANOMALOUS|NONE|WARNING|DANGER).*?"
            r"\**Danger Level\**\s*:\s*"
            r"([0-2])(?:\s*-\s*(?:NONE|WARNING|DANGER))?",
            re.DOTALL | re.IGNORECASE,
        )

        for phase_index, match in enumerate(
            phase_pattern.finditer(timeline_text), start=1
        ):

            raw_assessment = match.group(3).upper()
            danger_level = int(match.group(4))

            if raw_assessment in {"NORMAL", "NONE"}:
                assessment = "NORMAL"
            else:
                assessment = "ANOMALOUS"

            if danger_level not in VALID_DANGER_LEVELS:
                raise ValueError(
                    f"Danger Level non valido nella fase "
                    f"{phase_index}: {danger_level}"
                )

            expected_assessment = "NORMAL" if danger_level == 0 else "ANOMALOUS"

            if assessment != expected_assessment:
                raise ValueError(
                    f"Incoerenza nella fase {phase_index}: "
                    f"Assessment={assessment}, "
                    f"Danger Level={danger_level}"
                )

            phases.append(
                {
                    "phase": phase_index,
                    "start_time": float(match.group(1)),
                    "end_time": float(match.group(2)),
                    "assessment": assessment,
                    "danger_level": danger_level,
                }
            )

    # Il formato testuale ha precedenza sul JSON
    if phases:
        return phases

    # Formato JSON
    try:

        cleaned_report = final_report.strip()

        # Rimozione dei delimitatori Markdown ```json ... ```
        cleaned_report = re.sub(
            r"^\s*```(?:json)?\s*", "", cleaned_report, flags=re.IGNORECASE
        )

        cleaned_report = re.sub(r"\s*```\s*$", "", cleaned_report)

        data = json.loads(cleaned_report)

        timeline = data.get("timeline", [])

        if not isinstance(timeline, list):
            return []

        for phase_index, item in enumerate(timeline, start=1):

            start_time = float(item["start_time"])

            end_time = float(item["end_time"])

            assessment = str(item["assessment"]).upper()

            danger_level = int(item["danger_level"])

            if assessment not in {"NORMAL", "ANOMALOUS"}:
                raise ValueError(
                    f"Assessment non valido nella fase " f"{phase_index}: {assessment}"
                )

            if danger_level not in VALID_DANGER_LEVELS:
                raise ValueError(
                    f"Danger Level non valido nella fase "
                    f"{phase_index}: {danger_level}"
                )

            expected_assessment = "NORMAL" if danger_level == 0 else "ANOMALOUS"

            if assessment != expected_assessment:
                raise ValueError(
                    f"Incoerenza nella fase {phase_index}: "
                    f"Assessment={assessment}, "
                    f"Danger Level={danger_level}"
                )

            if end_time <= start_time:
                raise ValueError(
                    f"Intervallo temporale non valido "
                    f"nella fase {phase_index}: "
                    f"{start_time} - {end_time}"
                )

            phase = {
                "phase": phase_index,
                "start_time": start_time,
                "end_time": end_time,
                "assessment": assessment,
                "danger_level": danger_level,
            }

            # Campi opzionali
            if "anomaly_type" in item:
                phase["anomaly_type"] = item.get("anomaly_type")

            if "description" in item:
                phase["description"] = item.get("description")

            phases.append(phase)

    except json.JSONDecodeError:
        return []

    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Formato JSON dello Stage 2 non valido: " f"{exc}") from exc

    return phases


def get_video_duration(video_path):
    """
    Restituisce la durata reale del video in secondi.
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video:\n{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    cap.release()

    if fps <= 0:
        raise RuntimeError(f"FPS non validi per:\n{video_path}")

    return frame_count / fps


def build_virtual_manifest():
    """Costruisce il manifest della sequenza senza concatenare fisicamente i video."""
    segments = []
    current_time = 0.0

    for segment_index, video_name in enumerate(VIDEO_SEQUENCE):

        video_path = os.path.join(AI_VIDEO_DIR, video_name)

        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video AI non trovato:\n{video_path}")

        duration = get_video_duration(video_path)

        start_time = current_time
        end_time = start_time + duration

        segments.append(
            {
                "segment_index": segment_index,
                # Campo mantenuto per compatibilità con l'evaluator
                "segment_file": video_name,
                # Riferimento alla ground truth
                "source_file": video_name,
                "start_time": start_time,
                "end_time": end_time,
                "duration": duration,
            }
        )

        current_time = end_time

    manifest = {
        "video_id": SEQUENCE_ID,
        "composite_type": "virtual",
        "number_of_segments": len(segments),
        "total_duration": current_time,
        "segments": segments,
    }

    os.makedirs(VIRTUAL_DIR, exist_ok=True)

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)

    return manifest


def build_reports_text(clip_reports):
    """Organizza cronologicamente i report di Holmes-VAU."""
    return "\n\n".join(
        (
            f"CLIP {report['clip_index']}\n"
            f"START: {report['start_time']:.2f} seconds\n"
            f"END: {report['end_time']:.2f} seconds\n"
            f"HOLMES REPORT: {report['prediction']}"
        )
        for report in clip_reports
    )


def run_second_llm(
    system_prompt, user_prompt, prompt_id, stage_name, num_ctx=8192, num_predict=2048
):
    """Esegue una chiamata al secondo LLM."""
    print(f"\n{stage_name}")

    chat_args = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": TEMPERATURE,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
        "keep_alive": "30m",
    }

    if PROMPT_MODEL.lower() == "qwen":
        chat_args["think"] = False

    response = ollama.chat(**chat_args)
    content = response["message"].get("content", "").strip()

    print("\n OLLAMA DEBUG")
    print("done:", response.get("done"))
    print("done_reason:", response.get("done_reason"))
    print("prompt_eval_count:", response.get("prompt_eval_count"))
    print("eval_count:", response.get("eval_count"))
    print("content length:", len(content))

    if not content:
        raise RuntimeError(
            f"{stage_name}: il secondo modello ha restituito una risposta vuota."
        )

    return content


def analyze_single_clip_stage1(clip_report):
    """Valuta una singola clip mediante il primo prompt."""

    reports_text = build_reports_text([clip_report])

    system_prompt_evaluation, user_prompt_evaluation = get_prompt(
        model=PROMPT_MODEL, prompt_id=PROMPT_STAGE1_ID, reports_text=reports_text
    )

    return run_second_llm(
        system_prompt_evaluation,
        user_prompt_evaluation,
        PROMPT_STAGE1_ID,
        ("SECONDO LLM - STAGE 1 - " f"CLIP {clip_report['clip_index']}"),
    )


def combine_clip_evaluations(clip_evaluation_blocks):
    """Riunisce le valutazioni delle singole clip."""

    cleaned_blocks = []

    for clip_index, block in enumerate(clip_evaluation_blocks):

        cleaned = block.strip()

        # Rimozione dell'intestazione del report
        cleaned = re.sub(
            r"^\s*Clip Evaluations:\s*", "", cleaned, count=1, flags=re.IGNORECASE
        )

        # Rimozione dell'intestazione della clip generata da Qwen
        cleaned = re.sub(
            r"^\s*Clip\s+\d+\s*:?\s*", "", cleaned, count=1, flags=re.IGNORECASE
        )

        # Assegna l'indice effettivo della clip
        cleaned_blocks.append(f"Clip {clip_index}\n" f"{cleaned.strip()}")

    return "Clip Evaluations:\n\n" + "\n\n".join(cleaned_blocks)


def analyze_temporal_stage(clip_reports, clip_evaluations):
    """Ricostruisce la timeline dell'intera sequenza."""

    reports_text = build_reports_text(clip_reports)

    system_prompt_timeline, user_prompt_timeline = get_prompt(
        model=PROMPT_MODEL,
        prompt_id=PROMPT_STAGE2_ID,
        reports_text=reports_text,
        clip_evaluations=clip_evaluations,
    )

    return run_second_llm(
        system_prompt_timeline,
        user_prompt_timeline,
        PROMPT_STAGE2_ID,
        "SECONDO LLM - STAGE 2 - TEMPORAL RECONSTRUCTION",
        num_ctx=131072,
        num_predict=32768,
    )


def export_holmes_reports(clip_reports):
    """Esporta i report di Holmes-VAU senza i nomi dei video originali."""

    with open(HOLMES_EXPORT_PATH, "w", encoding="utf-8") as out:

        out.write("VIRTUAL COMPOSITE VIDEO REPORT\n\n")

        for report in clip_reports:
            out.write(f"CLIP {report['clip_index']}\n")
            out.write(f"START: {report['start_time']:.2f} seconds\n")
            out.write(f"END: {report['end_time']:.2f} seconds\n")
            out.write("HOLMES-VAU REPORT:\n")
            out.write(report["prediction"].strip() + "\n\n")

        out.write("=" * 80 + "\n")


# Caricamento di Holmes-VAU

print("\nCaricamento Holmes-VAU...")

model, tokenizer, generation_config, sampler = load_model(
    mllm_path, sampler_path, device
)

# Riduce le ripetizioni nei report generati
generation_config["repetition_penalty"] = 1.05


# Caricamento della sequenza e costruzione del manifest
VIDEO_SEQUENCE = load_video_sequence(SEQUENCE_PATH)
print("Video caricati:", len(VIDEO_SEQUENCE))

manifest = build_virtual_manifest()
segments = manifest["segments"]

print(f"\nSequence ID: {SEQUENCE_ID}")
print(f"Numero segmenti: {len(segments)}")
print(f"Durata totale: {manifest['total_duration']:.3f} secondi")


# Analisi delle singole clip
clip_reports = []
clip_evaluation_blocks = []

selected_frames_sequence_dir = os.path.join(
    RESULTS_DIR, "selected_frames", f"sequence_{SEQUENCE_ID}"
)

# Rimozione dei frame delle esecuzioni precedenti
if os.path.exists(selected_frames_sequence_dir):
    shutil.rmtree(selected_frames_sequence_dir)

os.makedirs(selected_frames_sequence_dir, exist_ok=True)

for segment in segments:

    clip_index = segment["segment_index"]
    start_time = float(segment["start_time"])
    end_time = float(segment["end_time"])

    video_path = os.path.join(AI_VIDEO_DIR, segment["source_file"])

    print(f"\nCLIP {clip_index}: {start_time:.2f}s - {end_time:.2f}s")
    print(f"Source: {segment['source_file']}")

    pred, history, frame_indices, anomaly_score = generate(
        video_path,
        holmes_prompt,
        model,
        tokenizer,
        generation_config,
        sampler,
        dense_sample_freq=dense_sample_freq,
        select_frames=select_frames,
        use_ATS=True,
    )

    # salvataggio dei frame selezionati
    segment_frames_dir = os.path.join(
        selected_frames_sequence_dir, f"segment_{clip_index:04d}"
    )

    save_selected_frames(video_path, frame_indices, segment_frames_dir)

    info_path = os.path.join(segment_frames_dir, "info.txt")

    with open(info_path, "w", encoding="utf-8") as f:
        f.write(f"SEQUENCE: {SEQUENCE_ID}\n")
        f.write(f"SEGMENT INDEX: {clip_index}\n")
        f.write(f"SOURCE FILE: {segment['source_file']}\n")
        f.write(f"GLOBAL START: {start_time:.2f}s\n")
        f.write(f"GLOBAL END: {end_time:.2f}s\n")
        f.write(f"FRAME INDICES: {frame_indices}\n")

    clip_report = {
        "clip_index": clip_index,
        "start_time": start_time,
        "end_time": end_time,
        "prediction": pred,
        "frame_indices": frame_indices,
        "anomaly_score": anomaly_score,
    }

    clip_reports.append(clip_report)

    # Stage 1: valutazione della singola clip
    clip_evaluation = analyze_single_clip_stage1(clip_report)

    clip_evaluation_blocks.append(clip_evaluation)


# Esportazione dei report Holmes-VAU
export_holmes_reports(clip_reports)

# Salvataggio delle valutazioni Stage 1
clip_evaluations = combine_clip_evaluations(clip_evaluation_blocks)

with open(CLIP_EVALUATIONS_PATH, "w", encoding="utf-8") as out:
    out.write(clip_evaluations + "\n")

# Stage 2: ricostruzione temporale
final_report = analyze_temporal_stage(clip_reports, clip_evaluations)


timeline_phases = extract_timeline_phases(final_report)

overall_danger_score = calculate_overall_danger_score(final_report, timeline_phases)

if overall_danger_score is not None:

    score_text = "\n\n" "Overall Danger Score:\n" f"{overall_danger_score} / 100"

else:

    score_text = "\n\n" "Overall Danger Score:\n" "NOT AVAILABLE"
final_report_with_score = final_report + score_text

evaluation_data = {
    "video_id": SEQUENCE_ID,
    "composite_type": "virtual",
    "second_model": OLLAMA_MODEL,
    "prompt_model": PROMPT_MODEL,
    "prompt_stage1_id": PROMPT_STAGE1_ID,
    "prompt_stage2_id": PROMPT_STAGE2_ID,
    "clip_evaluations": clip_evaluations,
    "total_duration": manifest.get("total_duration"),
    "overall_danger_score": overall_danger_score,
    "segments": [],
    "timeline_phases": timeline_phases,
}


for segment, report in zip(segments, clip_reports):

    evaluation_data["segments"].append(
        {
            "segment_index": report["clip_index"],
            "segment_file": segment["segment_file"],
            "source_file": segment["source_file"],
            "start_time": report["start_time"],
            "end_time": report["end_time"],
            "holmes_report": report["prediction"],
            "holmes_anomaly_score": (
                report["anomaly_score"].tolist()
                if hasattr(report["anomaly_score"], "tolist")
                else report["anomaly_score"]
            ),
        }
    )


with open(EVALUATION_PATH, "w", encoding="utf-8") as f:

    json.dump(evaluation_data, f, indent=4, ensure_ascii=False)

# Salvataggio dei risultati
with open(RESULTS_PATH, "w", encoding="utf-8") as out:

    out.write("VIRTUAL COMPOSITE VIDEO ANALYSIS\n")
    out.write("=" * 80 + "\n\n")

    out.write(f"TOTAL DURATION: " f"{manifest.get('total_duration', 'N/A')} seconds\n")

    out.write(f"NUMBER OF SEGMENTS: " f"{len(clip_reports)}\n")

    out.write(f"SECOND MODEL: {OLLAMA_MODEL}\n")

    out.write(f"PROMPT MODEL: {PROMPT_MODEL}\n")

    out.write(
        f"PROMPT STAGE 1 ID: {PROMPT_STAGE1_ID}\n"
        f"PROMPT STAGE 2 ID: {PROMPT_STAGE2_ID}\n\n"
    )

    out.write("=" * 80 + "\n")
    out.write("HOLMES-VAU CLIP REPORTS\n")
    out.write("=" * 80 + "\n\n")

    for report in clip_reports:

        out.write(f"CLIP {report['clip_index']}\n")

        out.write(f"START: {report['start_time']:.2f} seconds\n")

        out.write(f"END: {report['end_time']:.2f} seconds\n")

        out.write(f"SELECTED FRAMES: " f"{report['frame_indices']}\n")

        out.write("HOLMES-VAU REPORT:\n")

        out.write(report["prediction"].strip() + "\n")

        out.write("\n" + "-" * 80 + "\n\n")

    out.write("=" * 80 + "\n")
    out.write("SECOND-LEVEL LLM - STAGE 1 CLIP EVALUATIONS\n")
    out.write("=" * 80 + "\n\n")

    out.write(clip_evaluations + "\n")

    out.write("=" * 80 + "\n")
    out.write("SECOND-LEVEL LLM - STAGE 2 FINAL REPORT\n")
    out.write("=" * 80 + "\n\n")

    out.write(final_report + "\n")

    out.write("=" * 80 + "\n")
    out.write("SECOND-LEVEL LLM REPORT WITH SCORE\n")
    out.write("=" * 80 + "\n")

    out.write(final_report_with_score + "\n")


print("\nAnalisi completata.")
print(f"Overall Danger Score: {overall_danger_score}")
print(f"Risultati: {RESULTS_PATH}")
print(f"Evaluation: {EVALUATION_PATH}")
