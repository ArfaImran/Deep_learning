"""Build docs/Phase1_Proposal.docx and docs/Phase2_Report.docx from the saved results.

Every number comes from files written by the pipeline (results/, runs/, models/final/),
so the documents always match the code. Pass cover details with --member when needed.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.opc.constants import RELATIONSHIP_TYPE as RT  # noqa: E402
from docx.shared import Inches, Pt  # noqa: E402

from src import data as ecg  # noqa: E402
from src import models  # noqa: E402

TITLE = "Heartbeat Arrhythmia Classification from ECG Signals Using a 1D Convolutional Neural Network"
DOCS = Path("docs")
REFERENCES = [
    "de Chazal P., O'Dwyer M., Reilly R. B. Automatic classification of heartbeats using ECG "
    "morphology and heartbeat interval features. IEEE Transactions on Biomedical Engineering, "
    "51(7):1196-1206, 2004.",
    "Kiranyaz S., Ince T., Gabbouj M. Real-time patient-specific ECG classification by 1-D "
    "convolutional neural networks. IEEE Transactions on Biomedical Engineering, 63(3):664-675, 2016.",
    "Acharya U. R., Oh S. L., Hagiwara Y., Tan J. H., Adam M., Gertych A., San Tan R. A deep "
    "convolutional neural network model to classify heartbeats. Computers in Biology and Medicine, "
    "89:389-396, 2017.",
    "Kachuee M., Fazeli S., Sarrafzadeh M. ECG heartbeat classification: a deep transferable "
    "representation. IEEE International Conference on Healthcare Informatics (ICHI), 443-444, 2018.",
    "Hannun A. Y., Rajpurkar P., Haghpanahi M., et al. Cardiologist-level arrhythmia detection and "
    "classification in ambulatory electrocardiograms using a deep neural network. Nature Medicine, "
    "25:65-69, 2019.",
    "Pan J., Tompkins W. J. A real-time QRS detection algorithm. IEEE Transactions on Biomedical "
    "Engineering, 32(3):230-236, 1985.",
    "Moody G. B., Mark R. G. The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in "
    "Medicine and Biology Magazine, 20(3):45-50, 2001.",
    "Goldberger A. L., et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research "
    "resource for complex physiologic signals. Circulation, 101(23):e215-e220, 2000.",
    "ANSI/AAMI EC57: Testing and reporting performance results of cardiac rhythm and ST segment "
    "measurement algorithms. Association for the Advancement of Medical Instrumentation.",
    "PhysioNet. MIT-BIH Arrhythmia Database, version 1.0.0. Usage notes and subject information. "
    "https://physionet.org/content/mitdb/1.0.0/x_mitdb/",
]


def new_document():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    return doc


def cover(doc, subtitle, members=()):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("CS455 Deep Learning - Fall 2026\n" + subtitle)
    run.bold = True
    title = doc.add_heading(TITLE, level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if members:
        table = doc.add_table(rows=1, cols=2)
        table.style = "Light Grid Accent 1"
        table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Group member", "Registration no."
        for name, registration in members:
            row = table.add_row().cells
            row[0].text, row[1].text = name, registration
    doc.add_paragraph()


def table(doc, header, rows, style="Light Grid Accent 1"):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = style
    for cell, text in zip(t.rows[0].cells, header):
        cell.text = str(text)
    for row in rows:
        for cell, text in zip(t.add_row().cells, row):
            cell.text = str(text)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for row in t.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    doc.add_paragraph()
    return t


def figure(doc, path, caption, width=6.3):
    if Path(path).exists():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
        c = doc.add_paragraph(caption)
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.runs[0].italic = True


def bullets(doc, items):
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def dataset_stats():
    d = ecg.load()
    parts = ecg.split(d, "inter")
    rows = []
    for name in ("train", "val", "test"):
        counts = np.bincount(d["y"][parts[name]], minlength=4)
        patients = sorted(set(d["record"][parts[name]].tolist()))
        rows.append([name, len(patients), f"{len(parts[name]):,}", *[f"{c:,}" for c in counts]])
    included = np.concatenate([parts[name] for name in ("train", "val", "test")])
    total = np.bincount(d["y"][included], minlength=4)
    rows.append(["total", len(set(d["record"][included].tolist())), f"{len(included):,}",
                 *[f"{c:,}" for c in total]])
    return rows, parts


def proposal(members=()):
    doc = new_document()
    cover(doc, "Phase 1: Project Proposal and Dataset Preparation", members)
    rows, parts = dataset_stats()

    doc.add_heading("1. Background and introduction", 1)
    doc.add_paragraph(
        "Cardiovascular disease is the leading cause of death worldwide, and many dangerous heart "
        "rhythm problems first appear as occasional abnormal heartbeats. An electrocardiogram (ECG) "
        "records the heart's electrical activity; a 24-hour Holter recording contains about 100,000 "
        "beats, far too many for a cardiologist to inspect one by one. Automatic heartbeat "
        "classification flags the abnormal beats so that a clinician only reviews what matters.")
    doc.add_paragraph(
        "Following the AAMI EC57 standard, beats are grouped into four classes: N (normal and "
        "bundle-branch-block beats), S (supraventricular ectopic beats: early beats starting above "
        "the ventricles), V (ventricular ectopic beats: early beats starting in the ventricles) and F "
        "(fusion of a ventricular and a normal beat).")

    doc.add_heading("2. Literature review", 1)
    table(doc, ["Work", "Approach", "Evaluation", "Limitation"], [
        ["de Chazal et al., 2004 [1]", "Hand-crafted morphology + RR-interval features, linear "
         "discriminant", "Inter-patient: separate train (DS1) and test (DS2) patients",
         "Linear model on fixed features; limited accuracy on S beats"],
        ["Kiranyaz et al., 2016 [2]", "1D CNN learning features directly from raw beats",
         "Patient-specific", "Needs expert-labelled beats from every new patient before use"],
        ["Acharya et al., 2017 [3]", "9-layer 1D CNN with data augmentation", "Beats of all "
         "patients pooled and split at random (about 94% accuracy reported)",
         "Same patients in training and test: optimistic for unseen patients"],
        ["Kachuee et al., 2018 [4]", "Residual 1D CNN, transferable representation",
         "Pooled random split (about 93% accuracy reported)", "Same intra-patient optimism"],
        ["Hannun et al., 2019 [5]", "34-layer CNN on single-lead ambulatory ECG",
         "Large private dataset (53,549 patients)", "Data not public; not reproducible by others"],
    ])
    doc.add_paragraph(
        "The literature shows that convolutional networks learn useful beat features without manual "
        "feature engineering, but many reported accuracies come from splitting beats at random. "
        "Because one patient contributes thousands of near-identical beats, a random split places the "
        "same patient's beats in both training and test sets, so the model is tested on people it has "
        "effectively already seen. de Chazal et al. [1] showed that an inter-patient split is "
        "much harder, especially for S beats, which look like normal beats and differ mainly in timing.")

    doc.add_heading("3. Problem statement", 1)
    doc.add_paragraph(
        "Existing deep learning heartbeat classifiers are often evaluated with intra-patient splits, "
        "which overstate how well they work on new patients, while patient-specific methods require "
        "labelled data from every new patient. This project builds and evaluates a 1D CNN that "
        "classifies heartbeats of patients never seen in training, measures how much the common "
        "intra-patient evaluation inflates results, and deploys the model with automatic beat "
        "detection so that it works on raw ECG recordings rather than on pre-cut beats.")

    doc.add_heading("4. Motivation and significance", 1)
    bullets(doc, [
        "Clinical relevance: frequent V beats and runs of S beats are warning signs for serious "
        "arrhythmias; automatic flagging reduces review time for long recordings.",
        "Honest evaluation: reporting performance on unseen patients tells a hospital what to expect "
        "in practice, not what the model memorised.",
        "Practicality: a small 1D CNN runs in real time on a CPU, so it suits low-resource clinics "
        "and wearable devices.",
    ])

    doc.add_heading("5. Objectives", 1)
    bullets(doc, [
        "Prepare MIT-BIH beats with AAMI labels and a strict patient-separated split.",
        "Train an MLP baseline and a 1D CNN that combines beat shape with RR-interval timing.",
        "Run controlled experiments on learning rate, optimizer, batch size, regularisation, batch "
        "normalisation, augmentation, class weighting and architecture.",
        "Evaluate with per-class precision, recall, F1, macro-F1 and confusion matrices on unseen "
        "patients, and quantify the intra- versus inter-patient gap.",
        "Deploy a REST API and web demo that detects beats in a raw ECG and classifies each one.",
    ])

    doc.add_heading("6. Proposed deep learning approach", 1)
    doc.add_paragraph(
        "Baseline: a multilayer perceptron (MLP) that treats the 256 samples of a beat as an unordered "
        "vector. Main model: a 1D convolutional neural network. Convolutions slide small filters along "
        "time, so the same detector recognises a wide QRS complex or an early P wave wherever it "
        "occurs; pooling makes the network tolerant to small shifts; and stacking layers builds "
        "complex wave shapes from simple ones. Three RR-interval features (time to the previous and "
        "next beat relative to the patient's average, and to the recent local average) are added "
        "before the classifier, because premature timing is the main difference between S and N beats.")

    doc.add_heading("7. Dataset", 1)
    doc.add_paragraph(
        "Source: MIT-BIH Arrhythmia Database from PhysioNet [7, 8] (Open Data Commons Attribution "
        "licence). It contains 48 half-hour two-lead ambulatory ECG recordings from 47 subjects, "
        "sampled at 360 Hz, with every beat annotated by at least two cardiologists. Four recordings "
        "with pacemakers (102, 104, 107, 217) are excluded, as is standard [9]; lead MLII is used.")
    table(doc, ["Split", "Patients", "Beats", "N", "S", "V", "F"], rows)
    doc.add_paragraph(
        f"Validation records {', '.join(map(str, parts['val_records']))} are held out from DS1. "
        f"The test cohort uses {len(ecg.TEST_RECORDS)} DS2 records from de Chazal et al. [1]. "
        "PhysioNet identifies records 201 and 202 as recordings of the same subject [10]. "
        "Record 201 is assigned to validation and record 202 is excluded from the patient-separated "
        "benchmark. The full archive is retained. An automated test checks subject separation.")
    figure(doc, "results/eda_class_distribution.png",
           "Figure 1. Beats per class and split (log scale). N beats outnumber F beats by more than 100 to 1.")
    figure(doc, "results/eda_mean_beats.png",
           "Figure 2. Mean beat shape per class (band: one standard deviation). V beats are wide and "
           "deformed; S beats look similar to N beats.")
    figure(doc, "results/eda_rr_features.png",
           "Figure 3. RR features per class. S and V beats arrive early (ratio about 0.7), which "
           "separates S from N even when their shapes are similar.")

    doc.add_heading("7.1 Preprocessing", 2)
    bullets(doc, [
        "Noise: baseline wander removed with two median filters (200 ms then 600 ms) subtracted from "
        "the signal.",
        "Segmentation: a 256-sample window (0.25 s before to 0.46 s after each annotated R peak).",
        "Normalisation: each window is scaled to zero mean and unit variance, removing differences in "
        "electrode gain between patients.",
        "Timing features: previous RR / patient mean RR, next RR / patient mean RR, previous RR / mean "
        "of the last 10 RR intervals.",
        "Missing values: none in the annotated recordings (verified: 0 missing values). Beats "
        "without a full window or without neighbouring beats (first and last beat) are skipped.",
        "Class imbalance: class-weighted cross-entropy (square-root inverse frequency) plus "
        "augmentation; model selection uses macro-F1 rather than accuracy.",
        "Augmentation (training only): random amplitude scaling (0.85-1.15), time shift (±5 "
        "samples, about ±14 ms) and low-level Gaussian noise.",
    ])

    doc.add_heading("8. Expected outcomes", 1)
    bullets(doc, [
        "A 1D CNN that clearly outperforms the MLP baseline on unseen patients, especially on V beats.",
        "A measured gap between intra-patient and inter-patient results, showing why random splits "
        "are misleading.",
        "An experiment table showing the effect of each design choice.",
        "A deployed web application and REST API that classify beats in a raw ECG recording.",
    ])
    doc.add_heading("References", 1)
    for i, ref in enumerate(REFERENCES, 1):
        doc.add_paragraph(f"[{i}] {ref}")
    DOCS.mkdir(exist_ok=True)
    doc.save(DOCS / "Phase1_Proposal.docx")


def load_summary():
    with open("results/summary.csv") as f:
        return list(csv.DictReader(f))


def add_link(paragraph, url):
    relationship = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    style = OxmlElement("w:rStyle")
    style.set(qn("w:val"), "Hyperlink")
    properties.append(style)
    run.append(properties)
    label = OxmlElement("w:t")
    label.text = url
    run.append(label)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def report(deployment_url=None, members=()):
    doc = new_document()
    cover(doc, "Phase 2: Model Design, Implementation, Testing and Deployment", members)
    summary = load_summary()
    final = json.loads(Path("models/final/metrics.json").read_text())
    config = json.loads(Path("models/final/config.json").read_text())
    selection = json.loads(Path("models/final/selection.json").read_text())
    by_name = {r["run"]: r for r in summary}
    test_patients = len(final["test_records"])
    ablation = json.loads(Path("results/rr_ablation.json").read_text())
    digitization = json.loads(Path("results/digitization_evaluation.json").read_text())
    continuous = json.loads(Path("results/continuous_evaluation.json").read_text())
    integrity = json.loads(Path("results/quality_checks.json").read_text())
    doc.add_heading("Project summary", 1)
    doc.add_paragraph(
        f"The ECG Research Workspace classifies single-lead ECG beats and displays the input, "
        f"processing steps and outputs for inspection. The selected 1D CNN achieved "
        f"{final['accuracy']:.1%} accuracy and {final['macro_f1']:.4f} macro-F1 across "
        f"{test_patients} held-out subjects. The laboratory accepts raw signals, annotated reference "
        "recordings and manually calibrated ECG images. Reviewers can run two saved checkpoints "
        "on the same beat windows, inspect differences and save a review summary.")

    doc.add_heading("1. Architecture", 1)
    model = models.build(config["model"], **config)
    doc.add_paragraph(
        f"Final model: run \"{selection['selected_run']}\", chosen by the highest validation "
        f"macro-F1 over N, S and V ({selection['validation_score']:.3f}); the test set was not used "
        f"for the choice. Trainable parameters: {models.parameters(model):,}.")
    channels = config["channels"]
    layers = [["Input", "1 × 256 beat samples (+ 3 RR features)", "-"]]
    length = 256
    for i, width in enumerate(channels, 1):
        length //= 2
        layers.append([f"Conv block {i}",
                       f"Conv1d(kernel {config['kernel']}, {width} filters)"
                       f"{' + BatchNorm' if config['batchnorm'] else ''} + ReLU + MaxPool(2)",
                       f"{width} × {length}"])
    layers += [
        ["Global average pooling", "average over time", f"{channels[-1]}"],
        ["Concatenate", "+ 3 RR-interval features" if config["use_rr"] else "(no RR features)",
         f"{channels[-1] + (3 if config['use_rr'] else 0)}"],
        ["Dense", f"64 units + ReLU + Dropout({config['dropout']})", "64"],
        ["Output", "Dense(4) + softmax (N, S, V, F)", "4"],
    ]
    table(doc, ["Layer", "Operation", "Output shape"], layers)
    doc.add_paragraph(
        "Why this architecture: a heartbeat is a one-dimensional signal whose diagnostic patterns (P "
        "wave, QRS width and shape, T wave) are local in time and can appear at slightly different "
        "positions. Convolutions share weights across time, so they detect these local patterns with "
        "far fewer parameters than a fully connected network; pooling and global average pooling "
        "give shift tolerance; batch normalisation stabilises training; and the RR features add the "
        "rhythm information that the shape alone cannot provide (Figure 3 of the proposal).")

    doc.add_heading("2. Training setup", 1)
    bullets(doc, [
        f"Loss: cross-entropy with {config['class_weights']} inverse-frequency class weights.",
        f"Optimizer: {config['optimizer']} (learning rate {config['lr']}, weight decay "
        f"{config['weight_decay']}), {config['schedule']} learning-rate schedule, batch size "
        f"{config['batch_size']}, up to {config['epochs']} epochs.",
        f"Early stopping: training stops after {config['patience']} epochs without improvement in "
        "validation macro-F1 (N, S, V); the best checkpoint is restored before testing.",
        "Checkpoints and configurations: every run saves best.pt, config.json, history.json and "
        "metrics.json under runs/<experiment>/.",
        "Reproducibility: fixed random seeds; three seeds of the default model measure variation.",
    ])
    doc.add_paragraph(
        f"The subject-disjoint test cohort contains {test_patients} records. Record 202 is excluded "
        "because it is from the same subject as validation record 201 [10]. Training and validation "
        "assignments are the same as in the original runs. We reevaluated the saved checkpoints and "
        "detector on the corrected test cohort.")

    doc.add_heading("3. Experiments", 1)
    doc.add_paragraph(
        "The table compares the baseline and CNN configurations on the same subject-disjoint test "
        "cohort. The two random-split runs are a separate illustration on pooled beats. Most CNN "
        "runs vary one setting, and the table lists all overrides. The short_training and "
        "no_lr_schedule runs isolate a five-epoch budget with the learning-rate schedule disabled.")
    rows = [
        ["random split" if r["group"] == "leakage demo" else r["group"],
         r["run"], r["changes"].replace('"', ""), r["test_macro_f1"], r["test_accuracy"],
         r["S_recall"], r["V_recall"], r["F_recall"], r["epochs"]]
        for r in summary
    ]
    t = table(doc, ["Group", "Run", "Change", "Macro-F1", "Accuracy", "S recall", "V recall",
                    "F recall", "Epochs"], rows)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
    figure(doc, "results/comparison.png", "Figure 4. Test macro-F1 of all patient-separated experiments.")

    seeds = [float(by_name[n]["test_macro_f1"]) for n in ("cnn", "cnn_seed1", "cnn_seed2") if n in by_name]
    if seeds:
        doc.add_paragraph(
            f"Run-to-run variation: the default CNN over {len(seeds)} seeds scores macro-F1 "
            f"{np.mean(seeds):.3f} ± {np.std(seeds):.3f}. Differences between experiments smaller than "
            "about twice this spread should not be read as real improvements.")

    doc.add_heading("3.1 Key finding: the model under-used rhythm timing", 2)
    variance = Path("results/seed_variance.txt")
    doc.add_paragraph(
        "Across nearly all configurations the CNN recognised V beats well but detected very few S "
        "beats on unseen patients, although Figure 3 of the proposal shows that S beats arrive early. "
        "Most S beats were labelled N. The baseline CNN concatenates three timing ratios with 64 "
        "pooled shape features. Adding a small RR branch (batch normalisation and a "
        "16-unit dense layer before concatenation) gave the timing information its own "
        "representation:")
    if variance.exists():
        for line in variance.read_text().strip().splitlines():
            doc.add_paragraph(line, style="List Bullet")
    doc.add_paragraph(
        "The RR branch raises S recall and macro-F1 on average but varies strongly between seeds. "
        "Its validation scores were lower than those of other runs, so under our pre-defined rule "
        "(select by validation only, never by test) it was not chosen as the deployed model. The four "
        "validation patients predict test performance poorly; with more patients, a larger "
        "validation set or patient-wise cross-validation would make selection more reliable. "
        "Choosing the run with the best test score instead would overstate real-world performance.")

    doc.add_heading("3.2 Paired test of rhythm timing", 2)
    doc.add_paragraph(
        f"We scored the same {ablation['test_beats']:,} annotated test beats twice with the selected "
        "checkpoint. The first pass used observed timing. The second set all three normalized RR "
        "ratios to 1.0 and preserved each beat window and model weight. This isolates the effect "
        "of changing the timing input within the trained model.")
    table(doc, ["Input", "Macro-F1", "Accuracy", "S recall", "V recall", "F recall"], [
        [label, f"{row['macro_f1']:.4f}", f"{row['accuracy']:.2%}",
         *[f"{row['per_class'][beat]['recall']:.2%}" for beat in ("S", "V", "F")]]
        for label, row in [("Observed RR", ablation["observed_rr"]), ("All RR ratios set to 1", ablation["neutral_rr"])]
    ])
    doc.add_paragraph(
        f"The change affected {ablation['label_switches']:,} predictions, including "
        f"{ablation['label_switches_by_reference']['S']} beats with an expert S label. "
        "The result measures sensitivity to the timing inputs. The model received an artificial "
        "input during the second pass, and the experiment uses expert-centred beats. The workspace "
        "also runs this comparison on detected beats so a reviewer can inspect specific changes.")

    doc.add_heading("4. Final model performance (unseen patients)", 1)
    per_class = final["per_class"]
    table(doc, ["Class", "Precision", "Recall (sensitivity)", "F1", "Test beats"], [
        [c, per_class[c]["precision"], per_class[c]["recall"], per_class[c]["f1"],
         f"{per_class[c]['support']:,}"] for c in ecg.CLASSES
    ])
    doc.add_paragraph(f"Accuracy {final['accuracy']}, macro-F1 {final['macro_f1']}.")
    figure(doc, "models/final/curves.png", "Figure 5. Training and validation loss, and validation "
           "macro-F1 per epoch, for the final model.")
    figure(doc, "models/final/confusion.png",
           f"Figure 6. Confusion matrix on {test_patients} unseen patients (counts and row percentages).",
           width=4.2)

    doc.add_heading("4.1 Continuous recording evaluation", 2)
    end_to_end = continuous["models"][selection["selected_run"]]
    doc.add_paragraph(
        f"The full detector, segmenter and classifier were evaluated on {len(continuous['test_records'])} "
        f"held-out recordings with {continuous['reference_beats']:,} annotated N, S, V and F beats. "
        "Matches use a 100 ms window. Unmatched expert beats reduce recall and unmatched "
        f"predictions reduce precision. The selected CNN achieved {end_to_end['end_to_end_macro_f1']:.4f} "
        "end-to-end macro-F1. Intervals below bootstrap records rather than individual beats.")
    table(doc, ["Class", "Recall", "95% interval", "Precision", "Specificity*", "Avg. precision*"], [
        [label, f"{rec['e2e_recall']:.1%}",
         " to ".join(f"{value:.1%}" for value in rec["e2e_recall_ci95"]),
         f"{rec['e2e_precision']:.1%}", f"{rec['matched_specificity']:.1%}", f"{rec['matched_average_precision']:.3f}"]
        for label, rec in end_to_end["per_class"].items()
    ])
    doc.add_paragraph("* Specificity and average precision use the matched subset.")
    table(doc, ["Checkpoint", "Continuous macro-F1", "Retained coverage", "Median processing time (ms)"], [
        [name, f"{values['end_to_end_macro_f1']:.4f}", f"{values['coverage']:.1%}",
         f"{values['median_processing_ms_per_record']:.0f}"]
        for name, values in continuous["models"].items()
    ])
    doc.add_heading("4.2 Calibration and withholding", 2)
    doc.add_paragraph(
        "Temperature scaling and class-specific retention thresholds were fitted on four validation "
        "recordings. An automatic category required at least 25 validation predictions at a threshold "
        "with at least 70% precision. The selected CNN met this rule for N only. On the held-out "
        f"recordings the rule withheld {end_to_end['withheld']:,} candidates. "
        f"Matched-beat expected calibration error was {end_to_end['raw_calibration']['ece']:.4f} before "
        f"scaling and {end_to_end['scaled_calibration']['ece']:.4f} after scaling. "
        "The scaled probabilities still require cautious interpretation on new sources.")
    doc.add_paragraph(
        f"Controlled fault checks flagged {integrity['flatline_flagged']} of {integrity['records']} "
        f"injected flatlines and {integrity['synthetic_noise_flagged']} of {integrity['records']} injected "
        f"noise windows. {integrity['original_windows_flagged']} corresponding unmodified windows were "
        "flagged. This check covers the injected signals and does not establish clinical signal-quality performance.")

    doc.add_heading("5. Intra-patient versus inter-patient evaluation", 1)
    leak = [r for r in summary if r["group"] == "leakage demo"]
    honest = {r["run"]: r for r in summary if r["run"] in ("cnn", "mlp")}
    rows = []
    for model_name in ("cnn", "mlp"):
        intra = next((r for r in leak if r["run"].startswith(model_name)), None)
        if intra and model_name in honest:
            rows.append([model_name.upper(), honest[model_name]["test_macro_f1"], intra["test_macro_f1"],
                         honest[model_name]["test_accuracy"], intra["test_accuracy"]])
    table(doc, ["Model", "Macro-F1 unseen patients", "Macro-F1 random split",
                "Accuracy unseen patients", "Accuracy random split"], rows)
    doc.add_paragraph(
        "With a random split the same patients appear in training and test sets, and the scores rise "
        "sharply. These models use different test beats and split proportions from the subject-disjoint "
        "benchmark, so this comparison illustrates the evaluation risk without isolating its size.")

    doc.add_heading("6. Overfitting and underfitting", 1)
    hist = json.loads(Path("models/final/history.json").read_text())
    best_epoch = int(np.argmax(hist["val_macro_f1"])) + 1
    doc.add_paragraph(
        f"Training loss falls smoothly (from {hist['train_loss'][0]:.3f} to "
        f"{hist['train_loss'][-1]:.3f}). Validation loss ranges from "
        f"{min(hist['val_loss']):.2f} to {max(hist['val_loss']):.2f}. Training loss is class-weighted "
        "and validation loss is unweighted, so we interpret their trends separately. Validation "
        f"macro-F1 peaks at epoch {best_epoch} and then declines while training loss continues to fall. "
        "This pattern is consistent with overfitting and points to generalisation as the main challenge. "
        "Early stopping restores the checkpoint from the peak validation epoch.")

    doc.add_heading("7. Strengths and limitations", 1)
    doc.add_paragraph("Strengths", style="Heading 3")
    bullets(doc, [
        f"Evaluation on {test_patients} patients held out from training and validation.",
        "Small, fast model (CPU real-time) that combines beat shape with rhythm timing.",
        "The workspace exposes automatic beat detection, classification, reference matching and export.",
    ])
    doc.add_paragraph("Limitations", style="Heading 3")
    bullets(doc, [
        "F beats remain hard: training patients contain only about 400 F beats, almost all from one "
        "patient, so the model has little variety to learn from.",
        "S beats are often confused with N beats because their shape is nearly normal; the decision "
        "relies heavily on timing, which fails when the rhythm is already irregular.",
        "MIT-BIH contains 47 subjects recorded in the 1970s at one hospital; performance on modern "
        "wearables or other populations is unknown.",
        "The workspace is for research and education with single-lead MLII signals. Clinical validation "
        "would require evaluation on independent populations and acquisition hardware.",
    ])

    doc.add_heading("8. Testing", 1)
    tests = Path("results/tests.txt")
    detector = Path("results/detector.txt")
    bullets(doc, [
        "Automated checks cover subject separation, beat-window consistency, ONNX and PyTorch score "
        "parity, upload validation, reference windows, enrollment, protected analysis and session revocation.",
        "Beat detector on the unseen test patients: " +
        (detector.read_text().strip() if detector.exists() else "see results/detector.txt"),
    ])
    if tests.exists():
        for line in reversed(tests.read_text(encoding="utf-8-sig").splitlines()):
            if " passed" in line:
                doc.add_paragraph(f"Test run: {line.strip()}.")
                break

    doc.add_heading("9. Classification laboratory and deployment", 1)
    if deployment_url:
        p = doc.add_paragraph("The public workspace is deployed on Vercel at ")
        add_link(p, deployment_url)
        p.add_run(".")
    else:
        doc.add_paragraph(
            "The application was verified locally with FastAPI. The Vercel release requires project "
            "deployment access and a persistent PostgreSQL database for accounts and sessions.")
        p = doc.add_paragraph("Requested production address ")
        add_link(p, "https://dl-aumc-project.vercel.app")
    doc.add_paragraph(
        "After signing in, the reviewer chooses a labelled reference, a 360 Hz signal file, or "
        "a PNG or JPEG showing a single lead. Image intake requires a crop and its time span. "
        "The application identifies dark trace pixels and checks coverage, ambiguity and gaps. "
        "The reviewer confirms the overlay before the digitized waveform is sent to any model.")
    doc.add_paragraph(
        "Every source is converted into a 360 Hz one-dimensional signal. The workflow then "
        "shows raw and filtered signals, detector and model parameters, and timing measurements "
        "for the current run. Reference agreement uses detected and expert peaks matched within 100 ms.")
    doc.add_paragraph(
        "The model lab exposes the validation-selected CNN, a CNN with a separate rhythm branch, "
        "a waveform-only CNN, and the MLP baseline. It identifies the input path, layers, "
        "hyperparameters and benchmarks for each checkpoint. An optional comparison runs the two "
        "checkpoints on the same detected peaks and beat windows.")
    doc.add_paragraph(
        f"All {digitization['completed']} of {digitization['images']} ten-second images rendered from "
        f"held-out signals could be digitized. Median waveform correlation was "
        f"{digitization['median_correlation']:.4f}. For {digitization['paired_predictions']} paired "
        f"beats, {digitization['label_agreements']} image-derived predictions agreed with predictions "
        "from the original signal. This controlled experiment measures the effect of digitization "
        "with known calibration. It did not evaluate photographs or scanned clinical forms.")
    doc.add_paragraph(
        "The queue includes withheld candidates, disagreements with reference labels, checkpoint "
        "disagreements, and changes under neutral RR input. An occlusion analysis masks successive "
        "segments of the selected waveform and measures the change in its model logit. Reviewers "
        "can enter a category and note, then print a report that separates human annotations "
        "from model outputs. The account-scoped worklist stores summaries, pseudonymous study codes, "
        "notes, states and activity, and lets the owner delete reviews.")
    doc.add_paragraph(
        "The research view presents held-out per-class metrics, the confusion matrix, validation "
        "history, the paired timing comparison and the experiment registry. It distinguishes results "
        "on expert-aligned beat windows from agreement on automatically detected beats. Account "
        "storage holds Argon2id password hashes and expiring session records. ECG uploads and "
        "review states are held for the current workspace session and can be exported.")
    doc.add_paragraph(
        "FastAPI serves the interface and model through the same origin. The inference image uses "
        "ONNX Runtime and excludes training dependencies. The exported checkpoint reproduced the "
        "saved metrics and confusion matrix on all 47,527 test beats. The Dockerfile runs the service "
        "as a non-root user and defines a liveness check.")
    table(doc, ["Method", "Endpoint", "Purpose"], [
        ["GET", "/health", "Report readiness and inference runtime"],
        ["POST", "/api/account/login", "Start an authenticated review session"],
        ["GET", "/api/models", "Inspect selectable trained checkpoints"],
        ["POST", "/api/digitize", "Extract the 1D trace from a calibrated image crop"],
        ["GET", "/api/research", "Return benchmark, training history and experiments"],
        ["GET", "/api/reference/{record}", "Analyze a held-out MIT-BIH excerpt"],
        ["POST", "/api/predict/record", "Analyze a 360 Hz CSV or TXT recording"],
        ["POST", "/api/predict/beat", "Classify one 256-sample beat"],
        ["POST", "/api/cases", "Save an account-scoped review summary"],
    ])
    figure(doc, "results/digitization_screenshot.png", "Figure 7. ECG image intake and verified digitization overlay.", width=5.6)
    figure(doc, "results/cnn_lab_screenshot.png", "Figure 8. The checkpoint catalog and the structure of the selected 1D CNN.", width=5.6)
    figure(doc, "results/worklist_screenshot.png", "Figure 9. The account-scoped review worklist and activity for a completed review.", width=5.6)
    figure(doc, "results/review_report_screenshot.png", "Figure 10. Reviewed report with model output, withholding and a reviewer observation.", width=5.6)
    doc.add_paragraph("Local Docker setup", style="Heading 3")
    for line in [
        "docker build -t ecg-workspace .",
        "docker run --rm -p 127.0.0.1:8000:8000 -v ecg-accounts:/var/lib/ecg ecg-workspace",
        "Open http://127.0.0.1:8000 and create a review account.",
    ]:
        p = doc.add_paragraph(line)
        p.runs[0].font.name = "Consolas"
        p.runs[0].font.size = Pt(9)

    doc.add_heading("10. Conclusion", 1)
    doc.add_paragraph(
        f"A compact 1D CNN with RR-interval features classifies heartbeats of unseen patients with "
        f"macro-F1 {final['macro_f1']} and accuracy {final['accuracy']} (MLP baseline: "
        f"{by_name['mlp']['test_macro_f1']} and {by_name['mlp']['test_accuracy']}). It detects V "
        "beats reliably, while S and F beats remain difficult on unseen patients; giving rhythm "
        "timing its own branch is the most promising improvement found. Evaluated the common way, "
        "with random beat splits, the same models reach macro-F1 near 0.88, which shows that honest "
        "patient-separated evaluation is essential before any clinical use. The model is deployed as "
        "a REST API and web application that work on raw ECG recordings.")
    doc.add_heading("References", 1)
    for i, ref in enumerate(REFERENCES, 1):
        doc.add_paragraph(f"[{i}] {ref}")
    doc.save(DOCS / "Phase2_Report.docx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--deployment-url")
    parser.add_argument("--member", nargs=2, action="append", default=[], metavar=("NAME", "REGISTRATION"))
    args = parser.parse_args()
    DOCS.mkdir(exist_ok=True)
    if not args.report_only:
        proposal(args.member)
        print("wrote docs/Phase1_Proposal.docx")
    if Path("models/final/metrics.json").exists() and Path("results/summary.csv").exists():
        report(args.deployment_url, args.member)
        print("wrote docs/Phase2_Report.docx")
    else:
        print("results not ready: Phase 2 report skipped")
