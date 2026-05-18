from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import json

doc = Document()

style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(11)


def set_heading(doc, text, level, color=None):
    h = doc.add_heading(text, level=level)
    if color:
        for run in h.runs:
            run.font.color.rgb = RGBColor(*color)
    return h


def add_para(doc, text, bold=False, italic=False, size=11, space_after=6):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(space_after)
    return p


def shade_cell(cell, hex_fill, font_color=None):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), hex_fill)
    shd.set(qn('w:val'), 'clear')
    tcPr.append(shd)
    if font_color:
        for run in cell.paragraphs[0].runs:
            run.font.color.rgb = RGBColor(*font_color)


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        hdr_cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade_cell(hdr_cells[i], '1F3864', font_color=(255, 255, 255))
        hdr_cells[i].paragraphs[0].runs[0].bold = True
    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        for c_idx, val in enumerate(row):
            cells[c_idx].text = str(val)
            cells[c_idx].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if r_idx % 2 == 0:
                shade_cell(cells[c_idx], 'DCE6F1')
    return table


def add_hr(doc):
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement('w:pBdr')
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'), 'single')
    bottom.set(qn('w:sz'), '6')
    bottom.set(qn('w:space'), '1')
    bottom.set(qn('w:color'), '4472C4')
    pBdr.append(bottom)
    pPr.append(pBdr)


# ── Cover ────────────────────────────────────────────────────────────────────
doc.add_paragraph()
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run('CRAB Benchmark — Model Evaluation Report')
run.bold = True
run.font.size = Pt(22)
run.font.color.rgb = RGBColor(31, 56, 100)

doc.add_paragraph()
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
run2 = sub.add_run('Causal Reasoning and Benchmarking (CRAB)\nPrompt Engineering & Multi-Model Evaluation')
run2.font.size = Pt(13)
run2.italic = True
run2.font.color.rgb = RGBColor(68, 114, 196)

doc.add_paragraph()
date_p = doc.add_paragraph()
date_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
date_p.add_run('Date: March 31, 2026  |  Updated: April 8, 2026').font.size = Pt(11)

doc.add_page_break()

# ── 1. Project Overview ──────────────────────────────────────────────────────
set_heading(doc, '1. Project Overview', 1, color=(31, 56, 100))
add_para(doc, (
    'This report documents the evaluation of multiple large language models (LLMs) on the CRAB '
    '(Causal Reasoning and Benchmarking) dataset. The goal is to assess how well LLMs can understand '
    'and score causal relationships between real-world events described in news articles.'
))
add_para(doc, 'The project involves:')
bullets = [
    'Loading structured causal event pairs and graded causality examples from JSONL datasets',
    'Constructing prompts using predefined templates from prompts.json',
    'Sending prompts to LLMs via the NVIDIA NIM API (build.nvidia.com)',
    'Extracting structured answers from model outputs using regex parsing',
    'Comparing model predictions against human-annotated gold labels',
    'Identifying which models and prompts perform best for causal reasoning',
]
for b in bullets:
    p = doc.add_paragraph(style='List Bullet')
    p.add_run(b).font.size = Pt(11)

add_hr(doc)

# ── 2. Dataset ───────────────────────────────────────────────────────────────
set_heading(doc, '2. Dataset Description', 1, color=(31, 56, 100))
add_para(doc, 'Two JSONL files form the core of the CRAB benchmark:')

set_heading(doc, '2.1 Pairwise Causality Dataset  —  pairwise_causality.jsonl', 2)
add_para(doc, (
    'Each record contains two news articles describing two events. The task is to judge '
    'how much Event A caused Event B. Human annotators assigned a continuous causality '
    'score (0-100) and a discrete class label.'
))
add_table(doc,
    ['Property', 'Value'],
    [
        ['Total Records', '2,730'],
        ['Score Range', '0 to 99'],
        ['Average Score', '54.24'],
        ['Fields', 'topic_id, article_a, event_a, article_b, event_b, score, class'],
    ]
)
doc.add_paragraph()
add_para(doc, 'Class distribution across all 2,730 records:')
add_table(doc,
    ['Class', 'Label', 'Score Range', 'Count', 'Percentage'],
    [
        ['A', 'High Causality', '80 - 99', '728', '26.7%'],
        ['B', 'Medium Causality', '50 - 79', '696', '25.5%'],
        ['C', 'Low Causality', '1 - 49', '981', '35.9%'],
        ['D', 'No Causality', '~0', '325', '11.9%'],
    ]
)
doc.add_paragraph()

set_heading(doc, '2.2 Graded Causality Dataset  —  graded_causality.jsonl', 2)
add_para(doc, (
    'Each record presents an effect event and four candidate causes (A, B, C, D). '
    'The task is a multiple choice question: identify the most likely cause of the given effect.'
))
add_table(doc,
    ['Property', 'Value'],
    [
        ['Total Records', '3,600'],
        ['Format', 'Multiple choice with 4 options (A, B, C, D)'],
        ['Fields', 'topic_id, effect, choice_a, choice_b, choice_c, choice_d, correct'],
    ]
)
doc.add_paragraph()
add_para(doc, 'Correct answer distribution (roughly balanced across all four options):')
add_table(doc,
    ['Correct Answer', 'Count'],
    [['A', '895'], ['B', '811'], ['C', '928'], ['D', '966']]
)
doc.add_paragraph()
add_hr(doc)

# ── 3. Prompts ───────────────────────────────────────────────────────────────
set_heading(doc, '3. Prompt Templates', 1, color=(31, 56, 100))
add_para(doc, (
    'Five prompt templates are defined in prompts.json. Four are designed for pairwise '
    'causality data. One is designed for graded causality (MCQ) data.'
))

prompts_info = [
    ('3.1', 'pairwise_binary_w_context',
     'Binary yes/no — did Event 1 cause Event 2?',
     'Article A + Article B + Event 1 + Event 2',
     '"yes" or "no"',
     'Simplest causality check. Good for filtering clearly unrelated pairs.'),
    ('3.2', 'pairwise_bins_3_w_context',
     '3-class classification — High / Medium / Low causality',
     'Article A + Article B + Event 1 + Event 2',
     '<Answer>A/B/C</Answer>',
     'Coarser classification. [A] High [B] Medium [C] Low. Suitable for models that struggle with fine distinctions.'),
    ('3.3', 'pairwise_bins_4_w_context',
     '4-class classification — High / Medium / Low / No causality',
     'Article A + Article B + Event 1 + Event 2',
     '<Answer>A/B/C/D</Answer>',
     'Finer than 3-class. Adds a D class for No causality, separating it from Low.'),
    ('3.4', 'pairwise_score_w_context',
     'Continuous causality score from 0 to 100',
     'Article A + Article B + Event 1 + Event 2',
     '<Answer>score</Answer>',
     'Most informative prompt. Matches human annotation format. Requires chain-of-thought reasoning before answering.'),
    ('3.5', 'mcq_w_context',
     'Multiple choice — pick the most likely cause from A/B/C/D',
     '4 articles + effect event + 4 candidate causes (9 total placeholders)',
     '<Answer>A/B/C/D</Answer>',
     'Applies to graded_causality.jsonl ONLY. Incompatible with pairwise samples.'),
]

for num, name, task, inputs, output, note in prompts_info:
    set_heading(doc, f'{num}  {name}', 2)
    add_table(doc,
        ['Attribute', 'Detail'],
        [
            ['Task', task],
            ['Input', inputs],
            ['Expected Output', output],
            ['Notes', note],
        ]
    )
    doc.add_paragraph()

add_hr(doc)

# ── 4. Infrastructure ────────────────────────────────────────────────────────
set_heading(doc, '4. Infrastructure & Setup', 1, color=(31, 56, 100))

set_heading(doc, '4.1 API Configuration', 2)
add_table(doc,
    ['Component', 'Detail'],
    [
        ['API Provider', 'NVIDIA NIM — build.nvidia.com'],
        ['Base URL', 'https://integrate.api.nvidia.com/v1'],
        ['API Key Name', 'NVIDIABuild-Autogen-12'],
        ['Client Library', 'openai Python SDK (compatible with NVIDIA NIM OpenAI-style API)'],
        ['Temperature', '0.2  (low, for deterministic/consistent outputs)'],
        ['Max Tokens', '2048  (increased from 1024 to prevent answer truncation on score prompt)'],
    ]
)
doc.add_paragraph()

set_heading(doc, '4.2 Key Files in Project', 2)
add_table(doc,
    ['File', 'Purpose'],
    [
        ['pairwise_causality.jsonl', 'Pairwise causality dataset — 2,730 records'],
        ['graded_causality.jsonl', 'Graded causality dataset — 3,600 records'],
        ['prompts.json', '5 prompt templates (4 pairwise + 1 MCQ)'],
        ['crabRun.ipynb', 'Main Jupyter notebook — runs inference, saves results'],
        ['just_prompts.jsonl', 'Pre-built prompts from the sample for manual testing on build.nvidia.com'],
        ['prompt_results.jsonl', 'Output file — model predictions for each prompt on the sample'],
        ['pairwise_causality.py', 'Batch inference script for pairwise task'],
        ['graded_causality.py', 'Batch inference script for graded causality task'],
        ['pairwise_causality.sh', 'Shell script to run pairwise batch inference'],
        ['graded_causality.sh', 'Shell script to run graded batch inference'],
    ]
)
doc.add_paragraph()

set_heading(doc, '4.3 Models Tested', 2)
add_table(doc,
    ['Model ID', 'Provider', 'Size', 'Type', 'Status'],
    [
        ['nvidia/nvidia-nemotron-nano-9b-v2', 'NVIDIA', '9B', 'Reasoning / Thinking model', 'Tested'],
        ['meta/llama-3.3-70b-instruct', 'Meta', '70B', 'Instruction-tuned', 'Tested'],
        ['google/gemma-3-27b-it', 'Google', '27B', 'Instruction-tuned', 'Tested'],
        ['deepseek-ai/deepseek-r1-distill-qwen-32b', 'DeepSeek', '32B', 'Reasoning (distilled R1)', 'Tested — Best result'],
        ['mistralai/mistral-large', 'Mistral', 'Large', 'Instruction-tuned', 'Not available on plan'],
    ]
)
doc.add_paragraph()
add_hr(doc)

# ── 5. Test Sample ────────────────────────────────────────────────────────────
set_heading(doc, '5. Test Sample Used', 1, color=(31, 56, 100))
add_para(doc, 'A single pairwise example was used for all model evaluations in this session:')
add_table(doc,
    ['Field', 'Value'],
    [
        ['Topic ID', '1'],
        ['Event A (Cause)', 'A "pink tide" of left-leaning governments swept Latin America in the early 2000s.'],
        ['Event B (Effect)', 'In the 2010s, a right-wing political and conservative trend countered this tide.'],
        ['Article A', 'AFP news analysis — Latin America\'s see-sawing political map, the pink tide, and voter rejection of right-wing parties'],
        ['Article B', 'Analysis by Valesca Lima — advance of left-wing parties driven by pandemic mismanagement, economic crisis, and failure of right-wing populism'],
        ['Gold Score', '74 out of 100'],
        ['Gold Class', 'B — Medium Causality  (score range 50-79)'],
    ]
)
doc.add_paragraph()
add_para(doc, (
    'Why class B (Medium)? The right-wing backlash of the 2010s was partially caused by '
    'the leftist wave of the 2000s — Article B explicitly states the right-wing trend emerged '
    '"in clear reaction to the advances of progressives." However, other major contributing '
    'factors (pandemic mismanagement, economic crises, voter disillusionment) also played a role, '
    'making the causality medium rather than definitive.'
), italic=True)
add_hr(doc)

# ── 6. Results ───────────────────────────────────────────────────────────────
set_heading(doc, '6. Model Evaluation Results', 1, color=(31, 56, 100))

set_heading(doc, '6.1 Score Prompt Results  (pairwise_score_w_context)', 2)
add_para(doc, 'Gold score: 74  |  Gold class: B (Medium Causality, score 50-79)')
add_table(doc,
    ['Model', 'Predicted Score', 'Predicted Class', 'Gold Class', 'Match?', 'Score Diff'],
    [
        ['nvidia/nvidia-nemotron-nano-9b-v2', '85', 'A (High)', 'B (Medium)', 'No', '+11'],
        ['meta/llama-3.3-70b-instruct', '85', 'A (High)', 'B (Medium)', 'No', '+11'],
        ['google/gemma-3-27b-it', '85', 'A (High)', 'B (Medium)', 'No', '+11'],
        ['deepseek-ai/deepseek-r1-distill-qwen-32b', '70', 'B (Medium)', 'B (Medium)', 'YES', '-4'],
        ['mistralai/mistral-large', 'N/A', 'N/A', 'B (Medium)', '—', '—'],
    ]
)
doc.add_paragraph()

set_heading(doc, '6.2 All Prompt Results  —  nvidia/nvidia-nemotron-nano-9b-v2', 2)
add_table(doc,
    ['Prompt', 'Extracted Answer', 'Gold', 'Class Match?'],
    [
        ['pairwise_binary_w_context', 'yes', 'Causal (score 74)', 'Correct direction'],
        ['pairwise_bins_3_w_context', 'A (High)', 'B (Medium)', 'No'],
        ['pairwise_bins_4_w_context', 'A (High)', 'B (Medium)', 'No'],
        ['pairwise_score_w_context', '85 -> Class A', '74 -> Class B', 'No'],
        ['mcq_w_context', 'Skipped', '—', '—'],
    ]
)
doc.add_paragraph()
set_heading(doc, '6.3 DeepSeek R1 Distill 32B — 270-Sample Batch Evaluation', 2)
add_para(doc, (
    'Following the single-sample evaluation, deepseek-ai/deepseek-r1-distill-qwen-32b was run '
    'on the first 270 records of the pairwise causality dataset using the pairwise_score_w_context '
    'prompt. Results were saved to data/batch_270_results.jsonl.'
))
add_table(doc,
    ['Metric', 'Value'],
    [
        ['Model', 'deepseek-ai/deepseek-r1-distill-qwen-32b'],
        ['Prompt', 'pairwise_score_w_context'],
        ['Dataset', 'pairwise_causality.jsonl — first 270 records'],
        ['Total Evaluated', '270'],
        ['Correct (class match)', '107'],
        ['Overall Accuracy', '39.6%'],
        ['Mean Score Error (pred − gold)', '+1.99 (slight over-prediction)'],
        ['Mean Absolute Error (score)', '22.26'],
    ]
)
doc.add_paragraph()

add_para(doc, 'Per-class accuracy breakdown:')
add_table(doc,
    ['Class', 'Label', 'Gold Count', 'Correct', 'Accuracy'],
    [
        ['A', 'High Causality (≥80)', '68', '25', '36.8%'],
        ['B', 'Medium Causality (50–79)', '73', '17', '23.3%'],
        ['C', 'Low Causality (1–49)', '88', '65', '73.9%'],
        ['D', 'No Causality (~0)', '41', '0', '0.0%'],
    ]
)
doc.add_paragraph()

add_para(doc, 'Predicted class distribution across 270 samples:')
add_table(doc,
    ['Predicted Class', 'Count', 'Notes'],
    [
        ['A (High)', '59', ''],
        ['B (Medium)', '50', ''],
        ['C (Low)', '161', 'Over-represented — model rarely goes below score 1'],
        ['D (None)', '0', 'Model never predicted class D — score never reached 0'],
    ]
)
doc.add_paragraph()

add_para(doc, (
    'Key observation: the model never predicted class D (score 0 / No Causality). '
    'Even for event pairs with gold score ~0, the model assigned small positive scores (ending up in class C). '
    'This inflates C predictions and causes 0% recall on class D. '
    'Class B (Medium) also has low accuracy (23.3%) — the model frequently over-predicts into class A or '
    'under-predicts into class C for medium-causality pairs. '
    'Class C is well-handled at 73.9%, consistent with the model\'s tendency to assign conservative '
    'low-positive scores by default.'
), italic=True)

add_hr(doc)

# ── 7. Issues & Fixes ────────────────────────────────────────────────────────
set_heading(doc, '7. Issues Encountered & Fixes Applied', 1, color=(31, 56, 100))
add_table(doc,
    ['Issue', 'Root Cause', 'Fix Applied'],
    [
        ['ImportError: cannot import Mistral',
         'mistralai v2.x restructured the package',
         'Changed import to: from mistralai.client.sdk import Mistral'],
        ['args.dataset_path AttributeError',
         'Argument defined as --data-path but accessed as args.dataset_path',
         'Fixed to args.data_path in both Python scripts'],
        ['Wrong model string in .sh files',
         'Shell files passed gpt-4 but Python code checks for gpt4 (no hyphen)',
         'Updated shell files to use correct model strings'],
        ['JSONL files not found',
         'Default paths pointed to data/ subdirectory that did not exist',
         'Updated defaults to current directory'],
        ['model output content=None',
         'Nemotron-nano is a reasoning model — answer is in reasoning_content field, not content',
         'Updated run_prompt() to fall back to model_extra fields'],
        ['Score prompt truncated mid-sentence',
         'Reasoning models need more tokens to complete chain-of-thought before the Answer tag',
         'Increased max_tokens from 1024 to 2048'],
        ['IndexError on mcq_w_context prompt',
         'build_prompt passes 4 args but MCQ template requires 9 placeholders',
         'Added try/except in build_prompt; returns None and skips if incompatible'],
        ['openai ImportError inside Jupyter',
         'Jupyter kernel used a different Python environment from the terminal',
         'Ran !pip install openai inside a notebook cell'],
        ['typing_extensions ImportError in Jupyter',
         'Python 3.9 environment had old typing_extensions incompatible with latest openai SDK',
         'Ran !pip install --upgrade typing_extensions openai'],
        ['Jupyter not picking up file edits',
         'Jupyter caches cell source in memory; external file edits are not auto-reloaded',
         'Pasted corrected functions directly into new notebook cells'],
    ]
)
doc.add_paragraph()
add_hr(doc)

# ── 8. Key Findings ───────────────────────────────────────────────────────────
set_heading(doc, '8. Key Findings', 1, color=(31, 56, 100))

findings = [
    ('Over-confidence is the main problem across most models',
     'Three of four models (Nemotron-9B, LLaMA-3.3-70B, Gemma-3-27B) all predicted score 85 '
     'and class A (High), while the gold is 74 and class B (Medium). They all latched onto the '
     'explicit phrase "in clear reaction to" in the article and treated it as strong direct causation, '
     'without weighing other contributing factors mentioned in the same text.'),
    ('DeepSeek R1 Distill 32B is the best performer on this sample',
     'deepseek-ai/deepseek-r1-distill-qwen-32b predicted 70 (gold: 74) and correctly classified '
     'as class B. Its chain-of-thought reasoning explicitly acknowledged counter-factors '
     '(pandemic mismanagement, economic crisis) before arriving at a conservative score. '
     'It is the only model that got the class correct.'),
    ('Reasoning models have a different output format',
     'nvidia/nvidia-nemotron-nano-9b-v2 is a thinking/reasoning model. Its final answer appears '
     'in the reasoning_content field of the API response, not in content (which is None). '
     'Code must check model_extra fields as a fallback to avoid empty outputs.'),
    ('Reasoning models need more tokens',
     'The score prompt requires models to reason step-by-step before writing <Answer>. '
     'At max_tokens=1024, the Nemotron model was cut off mid-sentence before it could write '
     'the Answer tag, causing the extractor to fall back to finding "no" in the reasoning text '
     '(wrong). Increasing to 2048 fixed this.'),
    ('The score prompt is the most informative diagnostic tool',
     'The binary prompt only tells you yes/no. The bins prompts tell you A/B/C/D. '
     'The score prompt provides a continuous value closest to the human annotation format '
     'and forces chain-of-thought, making it the best tool for comparing models and '
     'diagnosing where prompt engineering is needed.'),
    ('MCQ prompt is dataset-specific and must not be mixed',
     'The mcq_w_context prompt needs 9 format placeholders (graded causality fields). '
     'Pairwise samples only have 4. The code must check compatibility before formatting '
     'prompts, otherwise an IndexError is raised.'),
    ('One NVIDIA API key covers all models',
     'All models on build.nvidia.com share one API key regardless of provider (Meta, Google, '
     'DeepSeek, Mistral, NVIDIA). No separate keys are needed per model.'),
    ('DeepSeek at 270 samples: 39.6% overall — class D is a blind spot',
     'On 270 pairwise samples the model achieves 39.6% class accuracy. Class C is strong at 73.9% '
     'but class D (No Causality) is 0% — the model never assigns a score of 0, always giving at '
     'least a small positive value. Class B (Medium) is also weak at 23.3% due to the model '
     'collapsing ambiguous pairs into class C or A. MAE on raw scores is 22.26 with a near-zero '
     'mean bias (+1.99), indicating the score distribution is roughly centered but with high variance.'),
]

for i, (title, detail) in enumerate(findings, 1):
    p = doc.add_paragraph(style='List Number')
    run = p.add_run(title + ':  ')
    run.bold = True
    run.font.size = Pt(11)
    p.add_run(detail).font.size = Pt(11)
    p.paragraph_format.space_after = Pt(8)

add_hr(doc)

# ── 9. Recommendations ────────────────────────────────────────────────────────
set_heading(doc, '9. Recommendations & Next Steps', 1, color=(31, 56, 100))

recs = [
    ('Use DeepSeek-r1-distill-qwen-32b as the primary model — baseline now established',
     'Already confirmed as the best performer on the single-sample test and run on 270 samples '
     '(39.6% accuracy). Run it across the remaining 2,460 pairwise records to complete the full '
     '2,730-record baseline. The batch script (run_batch_270.py) already supports resume — '
     'update N_SAMPLES to 2730.'),
    ('Prompt engineer for conservatism',
     'Add to the system prompt: "Be conservative — only assign High causality (score > 80) '
     'if the text explicitly and directly states causation with no confounding factors mentioned." '
     'This should reduce over-confidence in LLaMA, Gemma, and Nemotron.'),
    ('Force consideration of alternative factors',
     'Prepend to user prompt: "Before scoring, list all other factors besides Event 1 that '
     'the articles mention as contributors to Event 2. Then adjust your score downward for each '
     'additional factor found." This mirrors how human annotators reason.'),
    ('Fix class D (No Causality) recall — currently 0%',
     'The model never predicts score 0. Add explicit instructions to the system prompt: '
     '"If the articles describe completely unrelated events with no plausible mechanism of influence, '
     'assign a score of 0." Consider a post-processing threshold: if predicted score < 15 and '
     'the reasoning mentions no causal link, reclassify as D.'),
    ('Evaluate graded causality task separately',
     'graded_causality.jsonl has 3,600 MCQ records. Run graded_causality.py with the '
     'mcq_w_context prompt on a capable model. The roughly balanced label distribution means '
     'random baseline is ~25%; aim for well above that.'),
    ('Compare more models from build.nvidia.com',
     'Strong candidates to test next: meta/llama-4-maverick-17b, qwen/qwq-32b (another '
     'reasoning model), mistralai/mistral-large-3-675b-instruct-2512.'),
    ('Evaluate extract_answer robustness',
     'The fallback logic (yes/no/letter search) is fragile. If a model outputs "not no" or '
     '"answer is A but..." the extractor may fail. Consider enforcing stricter output format '
     'with system prompt instructions or using structured output / JSON mode.'),
]

for i, (title, detail) in enumerate(recs, 1):
    p = doc.add_paragraph(style='List Number')
    run = p.add_run(title + ':  ')
    run.bold = True
    run.font.size = Pt(11)
    p.add_run(detail).font.size = Pt(11)
    p.paragraph_format.space_after = Pt(8)

add_hr(doc)

# ── 10. Appendix ──────────────────────────────────────────────────────────────
set_heading(doc, '10. Appendix — Full Prompt Templates', 1, color=(31, 56, 100))
add_para(doc, 'The following are the complete prompt templates from prompts.json:')

prompts_data = json.load(open('C:/Users/krish/Desktop/CRAB/prompts.json'))
for entry in prompts_data:
    set_heading(doc, entry['prompt_name'], 2)
    add_para(doc, 'System Instruction:', bold=True)
    add_para(doc, entry['prompt_template']['instructions'], size=10)
    add_para(doc, 'Question Template:', bold=True)
    q = doc.add_paragraph()
    q.add_run(entry['prompt_template']['question']).font.size = Pt(10)
    q.paragraph_format.left_indent = Inches(0.3)
    if entry.get('source'):
        add_para(doc, f'Source: {entry["source"]}', italic=True, size=9)
    doc.add_paragraph()

out = 'C:/Users/krish/Desktop/CRAB/CRAB_Evaluation_Report.docx'
doc.save(out)
print('Saved:', out)
