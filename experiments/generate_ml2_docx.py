"""
Generates docs/ML2_Assignment_Report.docx following the exact VTU / ATME
College of Engineering Project Based Assessment (BAI702 - Machine Learning II)
structure, typography, page borders, tables, equations, and embedded PNG charts.
"""

import os
import json
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "experiments", "results")
FIGURES_DIR = os.path.join(BASE_DIR, "docs", "ml2_figures")
OUTPUT_DOCX = os.path.join(BASE_DIR, "docs", "ML2_Assignment_Report.docx")

with open(os.path.join(RESULTS_DIR, "benchmark_results.json"), "r") as f:
    BENCH_RESULTS = json.load(f)

with open(os.path.join(RESULTS_DIR, "lstm_mae.json"), "r") as f:
    LSTM_MAE = json.load(f)


def set_page_border(section):
    """Adds a double-line page border matching the VTU reference PDF."""
    sectPr = section._sectPr
    pgBorders = OxmlElement("w:pgBorders")
    pgBorders.set(qn("w:offsetFrom"), "page")
    for side in ("top", "left", "bottom", "right"):
        border = OxmlElement(f"w:{side}")
        border.set(qn("w:val"), "double")
        border.set(qn("w:sz"), "6")
        border.set(qn("w:space"), "24")
        border.set(qn("w:color"), "000000")
        pgBorders.append(border)
    sectPr.append(pgBorders)


def add_page_number_footer(section):
    """Adds bottom-right page number (suppressed on cover page via different_first_page_header_footer)."""
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(11)
    run.font.bold = True
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def style_run(run, size=12, bold=False, italic=False, color=RGBColor(0, 0, 0)):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def add_body_p(doc, text, space_after=8, line_spacing=1.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, italic=False):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    r = p.add_run(text)
    style_run(r, size=12, bold=bold, italic=italic)
    return p


def add_chapter_heading(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, size=14, bold=True)
    return p


def add_sub_heading(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, size=13, bold=True)
    return p


def add_label_p(doc, label_text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(label_text)
    style_run(r, size=12, bold=True)
    return p


def add_equation_p(doc, eq_text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(eq_text)
    style_run(r, size=11.5, bold=False, italic=False)
    return p


def add_bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.35
    r = p.add_run(text)
    style_run(r, size=12)
    return p


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for name in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{name}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "6")
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), "000000")
        borders.append(b)
    tblPr.append(borders)


def add_styled_table(doc, headers, rows, col_widths=None, center_cols=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)
    center_cols = center_cols or set()

    # Header
    hdr_cells = table.rows[0].cells
    for j, h in enumerate(headers):
        hdr_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j in center_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(h)
        style_run(r, size=10.5, bold=True)
        if col_widths:
            hdr_cells[j].width = Inches(col_widths[j])

    # Rows
    for i, row_data in enumerate(rows):
        row_cells = table.rows[i + 1].cells
        for j, val in enumerate(row_data):
            row_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = row_cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j in center_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            r = p.add_run(str(val))
            style_run(r, size=10.5, bold=False)
            if col_widths:
                row_cells[j].width = Inches(col_widths[j])
    return table


def add_figure(doc, filename, caption, width_in=5.8):
    path = os.path.join(FIGURES_DIR, filename)
    if not os.path.exists(path):
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(path, width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(10)
    r = p_cap.add_run(caption)
    style_run(r, size=10.5, bold=True, italic=True)


def build_report():
    doc = docx.Document()

    # Configure page setup
    section = doc.sections[0]
    section.page_width = Inches(8.27)   # A4
    section.page_height = Inches(11.69)
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)
    set_page_border(section)
    add_page_number_footer(section)

    # =========================================================================
    # PAGE 1: COVER PAGE (Matching Reference PDF)
    # =========================================================================
    def add_cover_line(text, size=12, bold=False, italic=False, space_after=6):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        style_run(r, size=size, bold=bold, italic=italic)
        return p

    add_cover_line("VISVESVARAYA TECHNOLOGICAL UNIVERSITY", size=14, bold=True, space_after=2)
    add_cover_line("“Jnana Sangama”, Belagavi-590018", size=13, bold=True, space_after=24)

    add_cover_line("PROJECT BASED ASSESSMENT ON", size=13, bold=True, space_after=8)
    add_cover_line(
        "‘PERFORMANCE EVALUATION OF MACHINE LEARNING AND OPTIMIZATION ALGORITHMS FOR CARBON-AWARE WORKLOAD SCHEDULING IN DISTRIBUTED EDGE COMPUTING’",
        size=13,
        bold=True,
        space_after=6,
    )
    add_cover_line("(Carbon-Aware ML Workload Scheduler)", size=12, italic=True, space_after=16)

    add_cover_line("Course Code: BAI702", size=12, bold=True, space_after=4)
    add_cover_line("Course Name: Machine Learning II", size=12, bold=True, space_after=4)
    add_cover_line("Semester: 7th Semester", size=12, bold=True, space_after=4)
    add_cover_line("Department: CSE-AI&ML", size=12, bold=True, space_after=14)

    add_cover_line("Submitted by", size=12, bold=True, space_after=8)
    add_styled_table(
        doc,
        headers=["Student Name", "USN"],
        rows=[
            ["[Student Name 1]", "[USN 1]"],
            ["[Student Name 2]", "[USN 2]"],
            ["[Student Name 3]", "[USN 3]"],
            ["[Student Name 4]", "[USN 4]"],
        ],
        col_widths=[2.6, 2.2],
        center_cols={1},
    )

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(12)

    add_cover_line("COURSE COORDINATOR", size=11.5, bold=False, space_after=2)
    add_cover_line("Prof Khateeja Ambareen", size=12.5, bold=True, space_after=2)
    add_cover_line("Assistant Professor Department of CSE-AI & ML", size=11.5, bold=False, space_after=16)

    add_cover_line("DEPARTMENT OF CSE (ARTIFICIAL INTELLIGENCE & MACHINE LEARNING)", size=12.5, bold=True, space_after=18)
    add_cover_line("ATME College of Engineering,", size=13, bold=True, space_after=2)
    add_cover_line("13th Kilometer, Mysore-Kanakapura-Bangalore Road Mysore-570028", size=12, bold=True, space_after=0)

    doc.add_page_break()

    # =========================================================================
    # PAGE 2: ABSTRACT
    # =========================================================================
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_abs.paragraph_format.space_before = Pt(4)
    p_abs.paragraph_format.space_after = Pt(14)
    style_run(p_abs.add_run("ABSTRACT"), size=14, bold=True)

    add_body_p(
        doc,
        "Machine learning workloads require substantial computational energy, and their operational carbon footprint varies widely across geographic regions and time of day depending on the underlying electricity grid mix. This report presents a controlled comparative study of the machine learning models and scheduling optimization algorithms implemented in the Carbon-Aware ML Workload Scheduler, alongside additional conceptual optimization approaches such as Deep Q-Networks (DQN), Soft Actor-Critic (SAC), Mixed-Integer Linear Programming (MILP), and Genetic Algorithms (GA)."
    )
    add_body_p(
        doc,
        "The Carbon-Aware ML Workload Scheduler distributes ML training, fine-tuning, preprocessing, and inference tasks across four heterogeneous edge regions: South India (IN-SO, coal and solar), Denmark West (DK-DK1, wind), Iceland (IS, geothermal), and Germany (DE, mixed). A two-layer PyTorch Long Short-Term Memory (CarbonLSTM) forecaster predicts 24-hour regional grid carbon intensity from the preceding 48 hours and is held fixed across all scheduling experiments so that performance differences are attributable solely to the scheduling strategies."
    )
    add_body_p(
        doc,
        "Six scheduling strategies are evaluated under identical cluster capacities, regional carbon traces, and a shared 200-job ML workload trace: Carbon-Unaware Baseline (Round-Robin), Spatial Shifting, Temporal Shifting, Combined Spatial + Temporal Heuristic, a Proximal Policy Optimization (PPO) Reinforcement Learning agent, and Combined + Live Migration. Models are evaluated using total carbon emissions (kg CO2), SLA deadline violations, system throughput (jobs/hr), average job completion time (hours), and scheduling decision overhead (ms/job)."
    )
    add_body_p(
        doc,
        "Experimental results demonstrate that capacity-aware Spatial Shifting achieves the strongest overall balance, reducing carbon emissions by 25.3% (from 68.247 kg to 50.989 kg) while lowering deadline violations from 21.5% to 0.5% and achieving the highest throughput (1.956 jobs/hr). Combined Spatial + Temporal shifting reduces carbon by 34.2% (44.895 kg) with 23.0% violations, whereas the PPO agent achieves 18.0% carbon reduction (55.984 kg) with 17.0% violations and 1.886 jobs/hr throughput. Adding Live Migration yields the deepest carbon reduction of 49.8% (34.233 kg) at the cost of increased queuing delay and deadline violations."
    )

    doc.add_page_break()

    # =========================================================================
    # PAGE 3: TABLE OF CONTENTS
    # =========================================================================
    add_chapter_heading(doc, "CONTENTS")
    add_styled_table(
        doc,
        headers=["Chapters", "Contents", "Page No."],
        rows=[
            ["1.", "INTRODUCTION", "4"],
            ["2.", "EXISTING ALGORITHMS IN THE CARBON-AWARE ML WORKLOAD SCHEDULER", "5–11"],
            ["3.", "ADDITIONAL ALGORITHMS FOR COMPARISON", "12–14"],
            ["4.", "COMPARATIVE ANALYSIS & EXPERIMENTAL RESULTS", "15–19"],
            ["5.", "HOW A FAIR EXPERIMENTAL COMPARISON WAS CONDUCTED", "20–21"],
            ["6.", "DISCUSSION", "22–23"],
            ["7.", "CONCLUSION", "24"],
            ["8.", "REFERENCES", "25"],
        ],
        col_widths=[0.9, 4.4, 1.0],
        center_cols={0, 2},
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 1: INTRODUCTION
    # =========================================================================
    add_chapter_heading(doc, "1. INTRODUCTION")
    add_body_p(
        doc,
        "The rapid adoption of deep learning and large-scale AI models has led to a sharp increase in datacenter and edge-cluster electricity consumption. However, the environmental impact of executing a machine learning workload depends heavily on both where and when it runs. Power grids powered by coal or fossil fuels exhibit high carbon intensity (e.g., ~620 gCO2/kWh in South India), whereas regions powered by wind or geothermal energy exhibit substantially lower emissions (e.g., ~120 gCO2/kWh in Denmark and ~18 gCO2/kWh in Iceland)."
    )
    add_body_p(
        doc,
        "Traditional workload schedulers operate in a carbon-unaware manner, routing tasks using round-robin or simple hardware-availability heuristics. While straightforward, carbon-blind placement misses major opportunities to shift compute toward greener regions (spatial shifting) or greener time windows such as midday solar peaks (temporal shifting)."
    )
    add_body_p(
        doc,
        "The Carbon-Aware ML Workload Scheduler addresses this challenge by combining real-time grid telemetry, deep-learning-based carbon forecasting, multi-criteria optimization heuristics, and reinforcement learning. The system manages four geographically distributed edge nodes (IN-SO, DK-DK1, IS, and DE) and schedules heterogeneous workloads including BERT-base, YOLOv8, Whisper-small, GPT-2 fine-tuning, ResNet-50 inference, and data preprocessing pipelines."
    )
    add_body_p(
        doc,
        "This report presents a rigorous, controlled experimental comparison of the scheduling algorithms and machine learning models within the project. To isolate scheduling performance, the PyTorch CarbonLSTM forecaster is held fixed across all runs, and every strategy is benchmarked on identical workloads, node capacities, deadlines, and regional carbon traces."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 2: EXISTING ALGORITHMS IN THE PROJECT
    # =========================================================================
    add_chapter_heading(doc, "2. EXISTING ALGORITHMS IN THE CARBON-AWARE ML WORKLOAD SCHEDULER")
    add_body_p(
        doc,
        "The Carbon-Aware ML Workload Scheduler integrates a deep learning time-series forecaster, a reinforcement learning placement agent, and three deterministic scheduling and migration algorithms."
    )

    # 2.1 Carbon-Unaware Baseline
    add_sub_heading(doc, "2.1 Carbon-Unaware Baseline (Round-Robin)")
    add_body_p(
        doc,
        "The Carbon-Unaware Baseline cycles sequentially across hardware-compatible edge nodes and dispatches every job immediately upon arrival (defer = 0) without inspecting regional carbon intensity or current node queue depth."
    )
    add_label_p(doc, "Mathematical Formulation:")
    add_equation_p(doc, "node_idx = (cursor mod N),   until GPU_total(node) >= job_GPU and RAM_total(node) >= job_RAM")
    add_label_p(doc, "Advantages:")
    add_bullet(doc, "Zero computational scheduling overhead (~0.000 ms per job).")
    add_bullet(doc, "Simple, deterministic, and distributes job count evenly across compatible nodes.")
    add_label_p(doc, "Limitations:")
    add_bullet(doc, "Completely ignores grid carbon intensity, leading to high CO2 emissions.")
    add_bullet(doc, "Ignores real-time node queue saturation, causing avoidable SLA deadline violations.")

    # 2.2 Spatial Shifting
    add_sub_heading(doc, "2.2 Spatial Shifting (Multi-Criteria Weighted Scoring)")
    add_body_p(
        doc,
        "Implemented in services/scheduler/spatial_shifter.py, Spatial Shifting filters healthy nodes with sufficient free GPU and memory resources, normalizes carbon intensity, network latency, and GPU cost across viable candidates, and selects the node with the lowest weighted cost."
    )
    add_label_p(doc, "Mathematical Equation:")
    add_equation_p(doc, "Score(n) = 0.6 * NormCarbon(n) + 0.2 * NormLatency(n) + 0.2 * NormCost(n)")
    add_equation_p(doc, "NormX(n) = (X(n) - X_min) / (X_max - X_min + epsilon)")
    add_label_p(doc, "Advantages:")
    add_bullet(doc, "Directly routes jobs away from high-carbon grids toward clean geothermal/wind nodes.")
    add_bullet(doc, "Capacity-aware filtering prevents overloading busy nodes and minimizes queuing delays.")
    add_label_p(doc, "Limitations:")
    add_bullet(doc, "Does not defer jobs in time to exploit upcoming solar or wind generation peaks.")
    add_bullet(doc, "Relies on fixed static weights (0.6, 0.2, 0.2) that do not adapt to workload urgency.")

    # 2.3 Temporal Shifting
    add_sub_heading(doc, "2.3 Temporal Shifting (Sliding-Window Greenest Window Search)")
    add_body_p(
        doc,
        "Implemented in services/scheduler/temporal_shifter.py and carbon_aggregator.py, Temporal Shifting searches the 24-hour CarbonLSTM forecast within a job's deadline slack window to find the contiguous execution window with minimum average carbon intensity. A job is deferred only if projected emissions drop by at least 20%."
    )
    add_label_p(doc, "Mathematical Equation:")
    add_equation_p(doc, "t* = argmin_{s in [0, deadline - duration]} (1 / D) * Sum_{t=s}^{s+D-1} ForecastCarbon(t)")
    add_equation_p(doc, "Defer if AvgCarbon(t*) <= 0.80 * CurrentCarbon")
    add_label_p(doc, "Advantages:")
    add_bullet(doc, "Exploits diurnal solar dips and wind forecasts without requiring cross-region data transfer.")
    add_bullet(doc, "Respects job-level deadline constraints and non-shiftable real-time inference flags.")
    add_label_p(doc, "Limitations:")
    add_bullet(doc, "Does not account for future queue congestion when multiple jobs defer to the same green hour.")
    add_bullet(doc, "Isolated temporal shifting cannot escape a persistently high-carbon regional grid.")

    # 2.4 Combined Heuristic
    add_sub_heading(doc, "2.4 Combined Spatial + Temporal Heuristic")
    add_body_p(
        doc,
        "Implemented in services/scheduler/main.py, the Combined Heuristic applies Spatial Shifting first to identify the optimal region and node, and then evaluates Temporal Shifting on that node's 24-hour forecast to defer execution when a >=20% greener window exists."
    )
    add_label_p(doc, "Advantages:")
    add_bullet(doc, "Captures both geographic clean-energy differences and temporal renewable peaks.")
    add_bullet(doc, "Achieves substantially deeper carbon reductions than either heuristic alone.")
    add_label_p(doc, "Limitations:")
    add_bullet(doc, "Sequential two-stage decision may defer jobs onto a clean node that becomes congested later.")

    # 2.5 PyTorch CarbonLSTM
    add_sub_heading(doc, "2.5 PyTorch CarbonLSTM Forecaster")
    add_body_p(
        doc,
        "Implemented in services/carbon-forecaster/train.py and predict.py, CarbonLSTM is a two-layer stacked Long Short-Term Memory neural network (hidden_size=64, dropout=0.2) followed by a linear output head. It takes a 48-hour historical sequence (SEQ_LENGTH=48) and predicts the next 24 hours (FORECAST_HORIZON=24) of regional carbon intensity."
    )
    add_label_p(doc, "Mathematical Equation:")
    add_equation_p(doc, "h_t, c_t = LSTM(x_t, (h_{t-1}, c_{t-1})),   y_hat_{t+1:t+24} = W * h_T + b")
    add_label_p(doc, "Advantages:")
    add_bullet(doc, "Captures non-linear diurnal and multi-day renewable patterns across diverse grid regions.")
    add_bullet(doc, "Provides consistent 24-hour lookahead forecasts for temporal shifting and RL.")
    add_label_p(doc, "Limitations:")
    add_bullet(doc, "Requires historical training data per region and periodic retraining if grid mixes change.")

    # 2.6 PPO RL Agent
    add_sub_heading(doc, "2.6 Proximal Policy Optimization (PPO) RL Agent")
    add_body_p(
        doc,
        "Implemented in rl-scheduler/train_agent.py and environment.py, the PPO agent uses Stable-Baselines3 with an MLP actor-critic policy (MlpPolicy). It observes a 21-dimensional state vector (4 nodes x 4 metrics + 4 job attributes + current hour) and selects from 12 discrete actions (4 nodes x 3 deferral options: 0h, 3h, 6h)."
    )
    add_label_p(doc, "Mathematical Equation (Clipped Surrogate Objective & Reward):")
    add_equation_p(doc, "L_CLIP(theta) = E_t [ min( r_t(theta) * A_t, clip(r_t(theta), 1 - eps, 1 + eps) * A_t ) ]")
    add_equation_p(doc, "Reward = 0.5 - (CarbonEmitted / 1500) - 10.0 * I(DeadlineViolated) - 0.05 * (Defer + Wait)")
    add_label_p(doc, "Advantages:")
    add_bullet(doc, "Jointly learns spatial placement, temporal deferral, and queue congestion avoidance.")
    add_bullet(doc, "Directly optimizes a multi-objective reward balancing carbon and SLA compliance.")
    add_label_p(doc, "Limitations:")
    add_bullet(doc, "Requires environment simulation and 40,000+ training timesteps to converge.")
    add_bullet(doc, "Discrete deferral options {0h, 3h, 6h} are coarser than continuous sliding-window search.")

    # 2.7 Migration Manager
    add_sub_heading(doc, "2.7 Dynamic Live Migration Algorithm")
    add_body_p(
        doc,
        "Implemented in services/scheduler/migration_manager.py, the Migration Manager monitors running checkpoint-capable jobs. If the current node's carbon intensity exceeds an available alternative node by more than 40% and remaining execution time exceeds checkpoint transfer overhead, the job is migrated."
    )
    add_label_p(doc, "Mathematical Equation:")
    add_equation_p(doc, "Migrate if Carbon(current) > 1.40 * Carbon(target)  and  T_remaining > Overhead(size, bw)")
    add_equation_p(doc, "Overhead(mins) = 10.0 + ((ModelSize_GB * 1024) / Bandwidth_Mbps) / 60.0")
    add_label_p(doc, "Advantages & Limitations:")
    add_bullet(doc, "Reactively mitigates mid-execution carbon spikes for maximum emissions reduction.")
    add_bullet(doc, "Incurs checkpointing overhead and re-queuing delays on target nodes.")

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 3: ADDITIONAL ALGORITHMS FOR COMPARISON (CONCEPTUAL)
    # =========================================================================
    add_chapter_heading(doc, "3. ADDITIONAL ALGORITHMS FOR COMPARISON")
    add_body_p(
        doc,
        "This chapter discusses additional machine learning and optimization algorithms that can be considered for extending the Carbon-Aware ML Workload Scheduler. These algorithms are explained conceptually; their performance values are not claimed as experimentally measured results in the current project."
    )

    add_sub_heading(doc, "3.1 Deep Q-Network (DQN)")
    add_body_p(
        doc,
        "DQN is a value-based reinforcement learning algorithm that approximates the optimal action-value function Q(s, a) using a deep neural network with experience replay and a target network."
    )
    add_equation_p(doc, "Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_{a'} Q_target(s', a') - Q(s, a) ]")
    add_bullet(doc, "Application: Can select among the 12 discrete (node, deferral) scheduling actions.")
    add_bullet(doc, "Limitation: Often exhibits higher variance than PPO in non-stationary multi-job queues.")

    add_sub_heading(doc, "3.2 Soft Actor-Critic (SAC)")
    add_body_p(
        doc,
        "SAC is an off-policy actor-critic algorithm that maximizes both expected cumulative reward and policy entropy, encouraging balanced exploration."
    )
    add_equation_p(doc, "J(pi) = Sum_t E [ r(s_t, a_t) + alpha * H(pi(. | s_t)) ]")
    add_bullet(doc, "Application: Well suited if deferral time is modeled as a continuous action in [0, max_defer].")
    add_bullet(doc, "Limitation: Higher implementation complexity and hyperparameter sensitivity.")

    add_sub_heading(doc, "3.3 Mixed-Integer Linear Programming (MILP)")
    add_body_p(
        doc,
        "MILP formulates workload scheduling over a finite horizon as an exact constrained optimization problem with binary decision variables x_{j,n,t} indicating whether job j starts on node n at hour t."
    )
    add_equation_p(doc, "min Sum_{j,n,t} C(n, t) * P_j * x_{j,n,t}   subject to GPU, RAM, and deadline constraints")
    add_bullet(doc, "Application: Provides a theoretical offline lower bound on carbon emissions.")
    add_bullet(doc, "Limitation: NP-hard scaling makes real-time online scheduling slow for large clusters.")

    add_sub_heading(doc, "3.4 Genetic Algorithm (GA)")
    add_body_p(
        doc,
        "Genetic Algorithms evolve a population of candidate schedules using selection, crossover, and mutation operators guided by a multi-objective fitness function."
    )
    add_bullet(doc, "Application: Useful for periodic batch re-optimization of queued jobs.")
    add_bullet(doc, "Limitation: Iterative population evaluation adds scheduling latency compared to greedy heuristics.")

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 4: COMPARATIVE ANALYSIS & EXPERIMENTAL RESULTS
    # =========================================================================
    add_chapter_heading(doc, "4. COMPARATIVE ANALYSIS & EXPERIMENTAL RESULTS")
    add_body_p(
        doc,
        "The algorithms in the Carbon-Aware ML Workload Scheduler differ in their decision paradigms, computational overhead, and ability to balance emissions against SLA deadlines."
    )

    add_label_p(doc, "Table 1. Conceptual Comparison of Algorithms")
    add_styled_table(
        doc,
        headers=["Algorithm", "Category", "Decision Scope", "Primary Project Role"],
        rows=[
            ["Round-Robin Baseline", "Carbon-Unaware Heuristic", "Spatial (Cyclic)", "Reference carbon-blind baseline"],
            ["Spatial Shifting", "Multi-Criteria Optimization", "Spatial (Carbon, Latency, Cost)", "Real-time greenest viable node selection"],
            ["Temporal Shifting", "Sliding-Window Search", "Temporal (24h Forecast)", "Deferring flexible jobs to low-carbon hours"],
            ["Combined Heuristic", "Two-Stage Heuristic", "Spatial + Temporal", "Joint region and time-window optimization"],
            ["PPO RL Agent", "Deep Reinforcement Learning", "Joint Spatial + Temporal", "Learned congestion-aware placement policy"],
            ["CarbonLSTM", "Supervised Deep Learning", "Time-Series Forecasting", "Fixed 24-hour regional carbon predictor"],
            ["Live Migration", "Threshold Heuristic", "Runtime Re-placement", "Mitigating mid-execution carbon spikes"],
            ["DQN / SAC (Conceptual)", "Reinforcement Learning", "Discrete / Continuous", "Alternative RL scheduling policies"],
            ["MILP / GA (Conceptual)", "Exact / Metaheuristic", "Global Batch Schedule", "Offline theoretical optimal benchmarking"],
        ],
        col_widths=[1.5, 1.5, 1.5, 1.9],
    )

    add_sub_heading(doc, "4.1 Experimentally Measured Results of the Scheduling Strategies")
    add_body_p(
        doc,
        "All six scheduling strategies were evaluated on the exact same 200-job ML workload trace arriving over 100 hours across the four heterogeneous edge nodes (IN-SO, DK-DK1, IS, DE), using identical 240-hour regional carbon traces and frozen PyTorch CarbonLSTM 24-hour forecasts (measured forecast MAE: IN-SO = 29.11, DE = 19.85, DK-DK1 = 8.07, IS = 0.72 gCO2/kWh)."
    )

    add_label_p(doc, "Table 2. Comparative Performance of the Scheduling Models (200 ML Jobs)")
    base_c = BENCH_RESULTS[0]["total_carbon_kg"]
    t2_rows = []
    for r in BENCH_RESULTS:
        pct = (1.0 - r["total_carbon_kg"] / base_c) * 100.0
        c_str = f"{r['total_carbon_kg']:.3f}" if r == BENCH_RESULTS[0] else f"{r['total_carbon_kg']:.3f} ({-pct:+.1f}%)"
        t2_rows.append([
            r["strategy"],
            c_str,
            f"{r['deadline_violations']} ({r['violation_rate_pct']:.1f}%)",
            f"{r['throughput_jobs_per_hr']:.3f}",
            f"{r['avg_completion_time_hr']:.3f}",
            f"{r['avg_sched_overhead_ms']:.3f}",
        ])

    add_styled_table(
        doc,
        headers=[
            "Scheduling Strategy",
            "Carbon Emissions (kg CO2) ↓",
            "Deadline Violations ↓",
            "Throughput (jobs/hr) ↑",
            "Avg Completion Time (h) ↓",
            "Overhead (ms/job) ↓",
        ],
        rows=t2_rows,
        col_widths=[1.45, 1.15, 1.0, 0.9, 0.95, 0.95],
        center_cols={1, 2, 3, 4, 5},
    )

    add_figure(doc, "fig1_carbon_emissions.png", "Figure 1. Total Carbon Emissions Across Scheduling Strategies (200 ML Jobs)", width_in=5.8)
    add_figure(doc, "fig2_sla_and_completion.png", "Figure 2. SLA Deadline Violations and Average Job Completion Time", width_in=6.1)
    add_figure(doc, "fig3_throughput_and_overhead.png", "Figure 3. System Throughput and Scheduling Decision Overhead", width_in=6.1)
    add_figure(doc, "fig4_carbon_vs_sla_pareto.png", "Figure 4. Carbon vs. SLA Trade-Off and Empirical Pareto Frontier", width_in=5.6)
    add_figure(doc, "fig5_multi_metric_radar.png", "Figure 5. Normalized Multi-Objective Performance Profile (1.0 = Best)", width_in=5.3)
    add_figure(doc, "fig6_baseline_improvement_heatmap.png", "Figure 6. Relative Percentage Gains vs. Carbon-Unaware Baseline", width_in=5.7)
    add_figure(doc, "fig7_lstm_regional_mae.png", "Figure 7. Fixed PyTorch CarbonLSTM 24-Hour Forecast MAE by Region", width_in=5.5)

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 5: HOW A FAIR EXPERIMENTAL COMPARISON WAS CONDUCTED
    # =========================================================================
    add_chapter_heading(doc, "5. HOW A FAIR EXPERIMENTAL COMPARISON WAS CONDUCTED")
    add_body_p(
        doc,
        "A controlled and fair experimental protocol is essential to ensure that observed performance differences arise from the scheduling algorithms themselves rather than external variance. The following controls were enforced in experiments/benchmark_ml2.py:"
    )

    steps = [
        ("1. Identical Edge Cluster & Hardware Constraints",
         "All strategies scheduled workloads onto the exact same four edge nodes defined in configs/nodes.yaml: edge-south-india (2 GPUs, 32 GB RAM), edge-denmark (4 GPUs, 64 GB RAM), edge-iceland (2 GPUs, 32 GB RAM), and edge-germany (4 GPUs, 64 GB RAM). Finite GPU and memory capacities were strictly enforced with FIFO queuing upon saturation."),
        ("2. Identical Carbon-Intensity Traces",
         "A single 240-hour regional carbon trace (generated with fixed random seed SEED = 42) was shared across all runs, capturing solar midday dips, wind fluctuations, and geothermal stability."),
        ("3. Fixed PyTorch CarbonLSTM Forecaster",
         "The CarbonLSTM model was trained once per region and frozen prior to scheduling evaluation. Temporal Shifting, Combined Heuristic, and PPO therefore operated under identical forecasting conditions."),
        ("4. Shared 200-Job ML Workload Trace",
         "The exact same 200 workloads (sampled from ResNet-50, DataPipeline, BERT-base, Whisper-small, YOLOv8, and GPT-2 profiles with identical arrival hours, durations, GPU/RAM needs, and SLA deadlines) were replayed for every strategy."),
        ("5. Consistent PPO Training & Deterministic Evaluation",
         "The PPO agent was trained in FairCarbonSchedulerEnv for 40,000 timesteps using the exact hyperparameters from rl-scheduler/train_agent.py (lr=3e-4, n_steps=2048, batch_size=64, gamma=0.99) and evaluated deterministically."),
        ("6. Multi-Metric Evaluation",
         "Strategies were evaluated across five complementary metrics: total carbon emissions (kg CO2), SLA deadline violations (%), throughput (jobs/hr), average completion time (hours), and per-job scheduling overhead (ms)."),
        ("7. Objective & Reproducible Reporting",
         "All metrics and figures were generated programmatically from logged simulation outputs (experiments/results/benchmark_results.json) without manual adjustment."),
    ]

    for title, desc in steps:
        add_label_p(doc, title)
        add_body_p(doc, desc)

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 6: DISCUSSION
    # =========================================================================
    add_chapter_heading(doc, "6. DISCUSSION")
    add_body_p(
        doc,
        "The experimental results reveal clear, interpretable trade-offs between carbon minimization, resource contention, and SLA deadline compliance across the six evaluated strategies."
    )
    add_body_p(
        doc,
        "First, Spatial Shifting emerged as the strongest overall policy for general-purpose edge scheduling. It reduced carbon emissions by 25.3% (68.247 kg to 50.989 kg) while simultaneously cutting deadline violations from 21.5% down to 0.5% (1 out of 200 jobs) and achieving the highest throughput (1.956 jobs/hr) and fastest average completion time (3.608 hours). This occurs because SpatialShifter filters for nodes with currently free GPU and memory before scoring carbon, latency, and cost, thereby avoiding congested queues while routing to clean regions such as Iceland and Denmark."
    )
    add_body_p(
        doc,
        "Second, Temporal Shifting in isolation performed poorly on SLA compliance, increasing deadline violations to 36.0% while saving only 4.7% carbon. Two mechanisms explain this result: (1) Round-Robin node assignment leaves jobs on high-carbon grids such as IN-SO, and (2) multiple deferrable jobs independently target the same greenest future hour, creating a 'thundering herd' queue pile-up that delays execution past deadlines."
    )
    add_body_p(
        doc,
        "Third, the Combined Spatial + Temporal Heuristic pushed carbon savings to 34.2% (44.895 kg), outperforming Spatial Shifting by ~6.1 kg CO2. However, because TemporalShifter does not model future queue occupancy when selecting a future window, deferral bursts raised deadline violations from 0.5% to 23.0% and lowered throughput to 1.307 jobs/hr."
    )
    add_body_p(
        doc,
        "Fourth, the PPO Reinforcement Learning agent achieved a balanced middle ground: 18.0% carbon reduction (55.984 kg), 17.0% deadline violations (outperforming the Baseline, Temporal, and Combined heuristics), and the second-highest throughput (1.886 jobs/hr). Penalizing deadline violations (beta = 10.0) and deferrals (delta = 0.05) taught the agent to avoid risky delays when queues are busy, at a negligible neural inference overhead of 0.227 ms per job."
    )
    add_body_p(
        doc,
        "Finally, Combined + Live Migration achieved the lowest total emissions of all strategies (34.233 kg, -49.8%) by executing 30 mid-run checkpoint migrations during >40% carbon differentials. However, checkpoint transfer overhead and re-queuing on already busy clean nodes increased average completion time to 29.072 hours and deadline violations to 42.5%, indicating that live migration should be reserved strictly for delay-tolerant background batch jobs."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 7: CONCLUSION
    # =========================================================================
    add_chapter_heading(doc, "7. CONCLUSION")
    add_body_p(
        doc,
        "This report presented a controlled experimental evaluation and comparative analysis of the machine learning models and optimization algorithms in the Carbon-Aware ML Workload Scheduler. With the PyTorch CarbonLSTM forecaster held fixed across all runs, six scheduling strategies were benchmarked on 200 ML workloads across four geographically distributed edge nodes."
    )
    add_body_p(
        doc,
        "The findings demonstrate that capacity-aware Spatial Shifting is the most effective default strategy for latency- and SLA-sensitive edge workloads, delivering 25.3% carbon savings with 99.5% deadline compliance (0.5% violations) and 1.956 jobs/hr throughput. For flexible batch workloads that tolerate longer turnaround times, Combined Spatial + Temporal shifting increases carbon savings to 34.2%, and Live Migration can push savings up to 49.8%. Meanwhile, the PPO reinforcement learning agent provides a competitive learned policy (18.0% carbon savings, 17.0% violations, 1.886 jobs/hr) that internalizes queue contention and SLA penalties."
    )
    add_body_p(
        doc,
        "Overall, the study confirms that carbon-aware scheduling can substantially reduce the environmental footprint of distributed AI workloads, provided that temporal deferral and live migration decisions explicitly account for finite node capacity and queue congestion."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 8: REFERENCES
    # =========================================================================
    add_chapter_heading(doc, "8. REFERENCES")
    refs = [
        "[1] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, “Proximal Policy Optimization Algorithms,” arXiv preprint arXiv:1707.06347, 2017.",
        "[2] S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory,” Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.",
        "[3] A. Radovanović et al., “Carbon-Aware Computing for Datacenters,” IEEE Transactions on Power Systems, vol. 38, no. 2, pp. 1270–1280, 2023.",
        "[4] A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, and N. Dormann, “Stable-Baselines3: Reliable Reinforcement Learning Implementations,” Journal of Machine Learning Research, vol. 22, no. 268, pp. 1–8, 2021.",
        "[5] M. Towers et al., “Gymnasium: A Standard Interface for Reinforcement Learning Environments,” Farama Foundation, 2024. Available: https://gymnasium.farama.org/",
        "[6] PyTorch Contributors, “PyTorch: Tensors and Dynamic Neural Networks in Python,” Official Documentation. Available: https://pytorch.org/",
        "[7] Electricity Maps, “Real-Time & Forecasted Carbon Intensity API Documentation,” 2025. Available: https://www.electricitymaps.com/",
    ]
    for ref in refs:
        add_body_p(doc, ref, space_after=8, line_spacing=1.35)

    doc.save(OUTPUT_DOCX)
    print(f"Successfully generated: {OUTPUT_DOCX}")


if __name__ == "__main__":
    build_report()
