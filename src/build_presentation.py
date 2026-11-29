"""Generate the 5-slide MalLens PowerPoint presentation (reports/MalLens_Presentation.pptx).

Run with:
    python -m src.build_presentation
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from src import config

GITHUB_URL = "https://github.com/Ujjwal-4/MalLens"

# Palette (dark-navy + slate + cyan/coral accents)
NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(30, 41, 59)
ACCENT = RGBColor(56, 189, 248)
CORAL = RGBColor(228, 87, 86)
LIGHT_BG = RGBColor(248, 250, 252)
CARD_BG = RGBColor(255, 255, 255)
BORDER = RGBColor(203, 213, 225)
TEXT_DARK = RGBColor(15, 23, 42)
WHITE = RGBColor(255, 255, 255)


def _add_header(slide, title: str, subtitle: str, page_num: int) -> None:
    """Add a consistent top banner and slide number."""
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.15))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.15), Inches(11.5), Inches(0.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = title
    p1.font.size = Pt(24)
    p1.font.bold = True
    p1.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.size = Pt(12)
    p2.font.color.rgb = ACCENT

    num_tb = slide.shapes.add_textbox(Inches(12.2), Inches(0.35), Inches(0.8), Inches(0.4))
    p_num = num_tb.text_frame.paragraphs[0]
    p_num.text = f"{page_num} / 5"
    p_num.alignment = PP_ALIGN.RIGHT
    p_num.font.size = Pt(12)
    p_num.font.bold = True
    p_num.font.color.rgb = ACCENT


def _add_card(slide, left: float, top: float, width: float, height: float, fill: RGBColor = CARD_BG) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = fill
    card.line.color.rgb = BORDER
    card.line.width = Pt(1)


def _set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def build_presentation(out_path: Path = config.REPORTS_DIR / "MalLens_Presentation.pptx") -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # Slide 1: Title, Academic Metadata & GitHub Link
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    _set_slide_bg(s1, NAVY)

    top_strip = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    top_strip.fill.solid()
    top_strip.fill.fore_color.rgb = ACCENT
    top_strip.line.fill.background()

    tag_pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(0.5), Inches(4.5), Inches(0.42))
    tag_pill.adjustments[0] = 0.45
    tag_pill.fill.solid()
    tag_pill.fill.fore_color.rgb = SLATE
    tag_pill.line.color.rgb = ACCENT
    tag_pill.line.width = Pt(1)
    tp = tag_pill.text_frame.paragraphs[0]
    tp.text = "TA-2 ASSIGNMENT  |  CYBER SECURITY & ML"
    tp.font.size = Pt(11)
    tp.font.bold = True
    tp.font.color.rgb = ACCENT
    tp.alignment = PP_ALIGN.CENTER

    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.15), Inches(0.1), Inches(2.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.1), Inches(7.1), Inches(2.65))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "MalLens"
    p.font.size = Pt(50)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Malware Classification Through System Behaviour Analysis Using Machine Learning"
    p2.font.size = Pt(19)
    p2.font.bold = True
    p2.font.color.rgb = ACCENT
    p2.space_before = Pt(6)

    p3 = tf.add_paragraph()
    p3.text = (
        "Explainable SOC triage & digital forensics from sandbox telemetry "
        "(API calls, file/registry changes, network & process IOCs) — zero live malware execution."
    )
    p3.font.size = Pt(12.5)
    p3.font.color.rgb = RGBColor(203, 213, 225)
    p3.space_before = Pt(10)

    # Right-side Academic / Student Metadata Card
    meta_card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.35), Inches(0.5), Inches(4.35), Inches(3.45))
    meta_card.adjustments[0] = 0.05
    meta_card.fill.solid()
    meta_card.fill.fore_color.rgb = SLATE
    meta_card.line.color.rgb = ACCENT
    meta_card.line.width = Pt(1.2)

    mtb = s1.shapes.add_textbox(Inches(8.58), Inches(0.65), Inches(3.9), Inches(3.15))
    mtf = mtb.text_frame
    mtf.word_wrap = True
    m_hdr = mtf.paragraphs[0]
    m_hdr.text = "PROJECT & STUDENT DETAILS"
    m_hdr.font.size = Pt(12)
    m_hdr.font.bold = True
    m_hdr.font.color.rgb = ACCENT

    details = [
        ("Submitted By", "Ujjwal Shakya"),
        ("Enrollment No.", "012300300002004049"),
        ("Course", "B.Tech – M.Tech CSE (Specialization in Cyber Security)"),
        ("Subject", "Artificial Assessment"),
        ("Faculty Name", "Dr. Neha Gahlan"),
        ("Submission", "TA-2 Assignment"),
    ]
    for label, val in details:
        dp = mtf.add_paragraph()
        dp.space_before = Pt(7)
        r1 = dp.add_run()
        r1.text = f"{label}: "
        r1.font.size = Pt(11)
        r1.font.bold = True
        r1.font.color.rgb = RGBColor(148, 163, 184)
        r2 = dp.add_run()
        r2.text = val
        r2.font.size = Pt(11.5)
        r2.font.bold = True
        r2.font.color.rgb = WHITE

    # 4 metric pills
    pills = [
        ("6 Families", "benign, ransomware, trojan,\nbackdoor, worm, spyware"),
        ("1,024 Features", "API freq, TF-IDF 2/3-grams,\nsemantics & host/net IOCs"),
        ("94.5% Accuracy", "0.997 ROC-AUC across\nhybrid real + synthetic data"),
        ("Explainable AI", "SHAP top-5 plain-English\nbehaviours + Streamlit UI"),
    ]
    for idx, (head, desc) in enumerate(pills):
        x = 0.65 + idx * 3.05
        box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.3), Inches(2.88), Inches(1.4))
        box.adjustments[0] = 0.08
        box.fill.solid()
        box.fill.fore_color.rgb = SLATE
        box.line.color.rgb = ACCENT
        box.line.width = Pt(1)
        ptf = box.text_frame
        ptf.word_wrap = True
        ph = ptf.paragraphs[0]
        ph.text = head
        ph.font.size = Pt(16)
        ph.font.bold = True
        ph.font.color.rgb = ACCENT
        ph.alignment = PP_ALIGN.CENTER
        pd_p = ptf.add_paragraph()
        pd_p.text = desc
        pd_p.font.size = Pt(11)
        pd_p.font.color.rgb = WHITE
        pd_p.alignment = PP_ALIGN.CENTER
        pd_p.space_before = Pt(6)

    # GitHub link box
    gh_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(6.05), Inches(12.05), Inches(0.85))
    gh_box.adjustments[0] = 0.1
    gh_box.fill.solid()
    gh_box.fill.fore_color.rgb = SLATE
    gh_box.line.color.rgb = RGBColor(100, 116, 139)
    ghtf = gh_box.text_frame
    ghp = ghtf.paragraphs[0]
    ghp.text = "GitHub Repository:  "
    ghp.font.size = Pt(15)
    ghp.font.bold = True
    ghp.font.color.rgb = WHITE
    run = ghp.add_run()
    run.text = GITHUB_URL
    run.font.size = Pt(15)
    run.font.bold = True
    run.font.color.rgb = ACCENT
    run.hyperlink.address = GITHUB_URL

    # ------------------------------------------------------------------
    # Slide 2: Datasets
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    _set_slide_bg(s2, LIGHT_BG)
    _add_header(s2, "Datasets & Leak-Free Preparation", "Hybrid real Cuckoo traces + synthetic IOC-rich telemetry", 2)

    _add_card(s2, 0.55, 1.4, 6.2, 5.7)
    tb2 = s2.shapes.add_textbox(Inches(0.8), Inches(1.55), Inches(5.7), Inches(5.3))
    tf2 = tb2.text_frame
    tf2.word_wrap = True

    sections = [
        ("1. Real Public Datasets", [
            "MalBehavD-V1: 1,000 real Cuckoo traces (500 benign, 500 malware).",
            "Mal-API-2019: 1,600 real Cuckoo traces across trojan, backdoor, worm, and spyware (400/family), normalized to CamelCase APIs.",
        ]),
        ("2. Synthetic IOC-Rich Supplement", [
            "2,390 template-simulated Cuckoo/CAPE reports covering all 6 families including ransomware + File, Registry, Network & Process IOCs.",
        ]),
        ("3. Deduplication & Leak-Free Split", [
            "4,985 raw -> 3,179 clean samples (removed 561 exact + 1,245 near-duplicates at 5-gram cosine >= 0.80).",
            "Stratified 80/20 split: 2,543 train / 636 held-out test (0 cross-split pairs >= 0.80).",
            "Safety: Zero live malware execution; parses CSV & JSON reports only.",
        ]),
    ]
    first = True
    for heading, bullets in sections:
        p = tf2.paragraphs[0] if first else tf2.add_paragraph()
        first = False
        p.text = heading
        p.font.size = Pt(15)
        p.font.bold = True
        p.font.color.rgb = NAVY
        p.space_before = Pt(8)
        for b in bullets:
            bp = tf2.add_paragraph()
            bp.text = f"• {b}"
            bp.font.size = Pt(12)
            bp.font.color.rgb = TEXT_DARK
            bp.space_before = Pt(4)

    _add_card(s2, 7.0, 1.4, 5.78, 5.7)
    fig_split = config.FIGURES_DIR / "02_class_balance_train_test.png"
    if fig_split.exists():
        s2.shapes.add_picture(str(fig_split), Inches(7.15), Inches(1.75), width=Inches(5.48))

    # ------------------------------------------------------------------
    # Slide 3: Methodology
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    _set_slide_bg(s3, LIGHT_BG)
    _add_header(s3, "Methodology — End-to-End ML Pipeline", "Modular, reproducible Python 3.10+ architecture (seed = 42)", 3)

    stages = [
        ("1. Ingestion & EDA", "src/data.py, src/eda.py", [
            "Parses Cuckoo/CAPE JSON & CSVs",
            "Normalizes to canonical JSONL",
            "Audits missingness & IOC coverage",
        ]),
        ("2. Feature Engineering", "src/features.py", [
            "1,024 train-fitted features:",
            "• API freq & TF-IDF 2/3-grams",
            "• Semantic tags & host/net IOCs",
        ]),
        ("3. Modeling & Tuning", "src/train.py", [
            "5-fold Stratified CV (macro-F1)",
            "Random Forest, XGBoost, SVM, LR",
            "Balanced class weights on train",
        ]),
        ("4. Evaluation", "src/evaluate.py", [
            "Strict held-out test set (636)",
            "Confusion matrix, ROC & PR curves",
            "Per-family F1 & error analysis",
        ]),
        ("5. Explainability & UI", "src/explain.py, app/", [
            "SHAP TreeExplainer (global/local)",
            "Top-5 plain-English behaviours",
            "Streamlit SOC triage dashboard",
        ]),
    ]
    for idx, (st_title, mod, pts) in enumerate(stages):
        x = 0.45 + idx * 2.52
        _add_card(s3, x, 1.5, 2.38, 3.6)
        hdr = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + 0.1), Inches(1.62), Inches(2.18), Inches(0.55))
        hdr.adjustments[0] = 0.12
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = NAVY
        hdr.line.fill.background()
        htf = hdr.text_frame
        hp = htf.paragraphs[0]
        hp.text = st_title
        hp.font.size = Pt(12.5)
        hp.font.bold = True
        hp.font.color.rgb = WHITE
        hp.alignment = PP_ALIGN.CENTER

        mtb = s3.shapes.add_textbox(Inches(x + 0.12), Inches(2.25), Inches(2.14), Inches(2.75))
        mtf = mtb.text_frame
        mtf.word_wrap = True
        mp0 = mtf.paragraphs[0]
        mp0.text = mod
        mp0.font.size = Pt(10.5)
        mp0.font.bold = True
        mp0.font.color.rgb = CORAL
        for pt in pts:
            mp = mtf.add_paragraph()
            mp.text = pt
            mp.font.size = Pt(11)
            mp.font.color.rgb = TEXT_DARK
            mp.space_before = Pt(6)

    _add_card(s3, 0.45, 5.35, 12.43, 1.75, fill=NAVY)
    btb = s3.shapes.add_textbox(Inches(0.7), Inches(5.5), Inches(11.9), Inches(1.45))
    btf = btb.text_frame
    btf.word_wrap = True
    bp0 = btf.paragraphs[0]
    bp0.text = "Leakage Prevention & Engineering Rigour"
    bp0.font.size = Pt(15)
    bp0.font.bold = True
    bp0.font.color.rgb = ACCENT
    for line in [
        "• API vocabulary, TF-IDF vectorizers, feature scalers, and class weights are fitted strictly on the training split.",
        "• Optional sandbox metadata (sandbox_score, sample_size_bytes, duration) is excluded from features to prevent label leakage.",
        "• Verified by 29 automated pytest checks covering data parsing, leakage audit, training, evaluation, SHAP, and Streamlit UI.",
    ]:
        lp = btf.add_paragraph()
        lp.text = line
        lp.font.size = Pt(12)
        lp.font.color.rgb = WHITE
        lp.space_before = Pt(4)

    # ------------------------------------------------------------------
    # Slide 4: Results
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    _set_slide_bg(s4, LIGHT_BG)
    _add_header(s4, "Results — Model Performance & SHAP Insights", "Held-out test evaluation (636 samples) & global feature drivers", 4)

    rows, cols = 5, 6
    table_shape = s4.shapes.add_table(rows, cols, Inches(0.55), Inches(1.35), Inches(12.23), Inches(1.95))
    tbl = table_shape.table
    headers = ["Model", "CV Macro-F1", "Test Accuracy", "Test Macro-F1", "ROC-AUC (OvR)", "PR-AUC"]
    data = [
        ["XGBoost", "0.9323", "94.50%", "0.9425", "0.9968", "0.9870"],
        ["Random Forest (Active Demo)", "0.9318", "93.71%", "0.9382", "0.9961", "0.9854"],
        ["Logistic Regression", "0.9171", "91.35%", "0.9148", "0.9771", "0.9551"],
        ["SVM (Linear)", "0.9186", "90.72%", "0.9137", "0.9776", "0.9174"],
    ]
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(11.5)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER
    for r_idx, row_vals in enumerate(data, start=1):
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(226, 232, 240) if r_idx == 2 else CARD_BG
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(11)
            p.font.bold = (r_idx in (1, 2))
            p.font.color.rgb = TEXT_DARK
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER

    _add_card(s4, 0.55, 3.45, 6.0, 3.75)
    fig_cm = config.FIGURES_DIR / "04_confusion_matrix.png"
    if fig_cm.exists():
        s4.shapes.add_picture(str(fig_cm), Inches(0.65), Inches(3.75), width=Inches(5.8))

    _add_card(s4, 6.78, 3.45, 6.0, 3.75)
    fig_shap = config.FIGURES_DIR / "05_shap_summary_bar.png"
    if fig_shap.exists():
        s4.shapes.add_picture(str(fig_shap), Inches(6.95), Inches(3.52), width=Inches(5.65))

    # ------------------------------------------------------------------
    # Slide 5: Demonstration & GitHub Link
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    _set_slide_bg(s5, LIGHT_BG)
    _add_header(s5, "Demonstration — Streamlit SOC Triage UI", "Interactive report upload, SHAP explanations, IOCs & timeline", 5)

    _add_card(s5, 0.55, 1.4, 6.1, 4.45)
    tb5 = s5.shapes.add_textbox(Inches(0.8), Inches(1.55), Inches(5.6), Inches(4.15))
    tf5 = tb5.text_frame
    tf5.word_wrap = True
    p5_0 = tf5.paragraphs[0]
    p5_0.text = "Live Demo Workflow (app/streamlit_app.py)"
    p5_0.font.size = Pt(16)
    p5_0.font.bold = True
    p5_0.font.color.rgb = NAVY

    demo_bullets = [
        "1. Launch locally:  streamlit run app/streamlit_app.py",
        "2. Upload Cuckoo/CAPE JSON or CSV (supports sequence CSV, MalBehavD-V1 CSV, or bundled demo JSONs).",
        "3. Inspect Predicted Family, Confidence %, API count & IOC count.",
        "4. Review Top-5 Plain-English Behaviours + SHAP contribution bar chart.",
        "5. Triage tabbed IOCs (Files, Registry, Network, Processes) & API Execution Timeline.",
    ]
    for b in demo_bullets:
        bp = tf5.add_paragraph()
        bp.text = b
        bp.font.size = Pt(12.5)
        bp.font.color.rgb = TEXT_DARK
        bp.space_before = Pt(9)

    _add_card(s5, 6.85, 1.4, 5.93, 4.45)
    tb5r = s5.shapes.add_textbox(Inches(7.1), Inches(1.55), Inches(5.45), Inches(4.15))
    tf5r = tb5r.text_frame
    tf5r.word_wrap = True
    p5r_0 = tf5r.paragraphs[0]
    p5r_0.text = "Verified Demo Test Results"
    p5r_0.font.size = Pt(16)
    p5r_0.font.bold = True
    p5r_0.font.color.rgb = NAVY

    ver_bullets = [
        "• Verified Demo CSV: data/raw/verified_demo_samples.csv (20 samples x 6 families = 120 unseen test samples).",
        "• End-to-End Accuracy: 120 / 120 (100%) exact family match, minimum confidence 99.0%.",
        "• Example SHAP Driver (Ransomware): elevated crypto API share, bcdedit recovery tampering, high file deletions.",
        "• Automated Test Suite: 29 / 29 pytest checks passing.",
    ]
    for b in ver_bullets:
        bp = tf5r.add_paragraph()
        bp.text = b
        bp.font.size = Pt(12.5)
        bp.font.color.rgb = TEXT_DARK
        bp.space_before = Pt(9)

    _add_card(s5, 0.55, 6.05, 12.23, 1.05, fill=NAVY)
    ftb = s5.shapes.add_textbox(Inches(0.8), Inches(6.22), Inches(11.7), Inches(0.75))
    ftf = ftb.text_frame
    fp = ftf.paragraphs[0]
    fp.text = "Source Code & Full Documentation:  "
    fp.font.size = Pt(15)
    fp.font.bold = True
    fp.font.color.rgb = WHITE
    frun = fp.add_run()
    frun.text = GITHUB_URL
    frun.font.size = Pt(15)
    frun.font.bold = True
    frun.font.color.rgb = ACCENT
    frun.hyperlink.address = GITHUB_URL

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path


def main() -> int:
    path = build_presentation()
    print(f"Saved 5-slide presentation to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
