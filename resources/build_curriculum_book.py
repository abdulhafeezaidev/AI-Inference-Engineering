from pathlib import Path
import html as html_lib
import re
import shutil
import subprocess
from markdown_it import MarkdownIt

ROOT = Path(__file__).parent
source = ROOT / 'AI_INFERENCE_ENGINEERING_CURRICULUM.md'
html_path = ROOT / 'AI_INFERENCE_ENGINEERING_CURRICULUM_BOOK.html'
pdf_path = ROOT / 'AI_INFERENCE_ENGINEERING_CURRICULUM_BOOK.pdf'

text = source.read_text(encoding='utf-8')

md = MarkdownIt('commonmark', {'html': True, 'breaks': False, 'typographer': False}).enable('table').enable('strikethrough')
body = md.render(text)

# Add deterministic slug IDs to headings and build a crisp nested H2/H3 sidebar TOC
used_ids = {}
toc_items = []
def add_heading_id(match):
    level = int(match.group(1))
    inner = match.group(2)
    plain = html_lib.unescape(re.sub(r'<[^>]+>', '', inner)).strip()
    slug = re.sub(r'[^a-z0-9]+', '-', plain.lower()).strip('-') or f'sec-{level}'
    count = used_ids.get(slug, 0)
    used_ids[slug] = count + 1
    if count:
        slug = f'{slug}-{count}'
    if level in (2, 3):
        toc_items.append((level, slug, plain))
    return f'<h{level} id="{slug}">{inner}</h{level}>'

body = re.sub(r'<h([1-6])>(.*?)</h\1>', add_heading_id, body, flags=re.S)

toc_parts = ['<span class="toctitle">Contents</span><ul>']
in_sub = False
for level, slug, label in toc_items:
    safe_label = html_lib.escape(label)
    if level == 2:
        if in_sub:
            toc_parts.append('</ul></li>')
            in_sub = False
        toc_parts.append(f'<li><a href="#{slug}"><strong>{safe_label}</strong></a>')
    else:
        if not in_sub:
            toc_parts.append('<ul>')
            in_sub = True
        toc_parts.append(f'<li><a href="#{slug}">{safe_label}</a></li>')
if in_sub:
    toc_parts.append('</ul></li>')
toc_parts.append('</ul>')
toc_html = '\n'.join(toc_parts)

# Interactive checkboxes in lists and tracker tables
body = re.sub(r'<li>\s*(?:<p>)?\[ \]\s*', '<li><label class="task-row"><input class="task" type="checkbox"> ', body)
body = re.sub(r'<li>\s*(?:<p>)?\[x\]\s*', '<li><label class="task-row"><input class="task" type="checkbox" checked> ', body)
body = re.sub(r'(<li><label class="task-row"><input[^>]*> .*?)</li>', r'\1</label></li>', body, flags=re.S)
body = re.sub(r'(<label class="task-row"><input[^>]*>\s*<strong>\[MINOR\])', r'<label class="task-row minor-task"><input class="task" type="checkbox"> <strong>[MINOR]', body)
body = body.replace('<td><code>[ ]</code></td>', '<td style="text-align:center;"><input class="task" type="checkbox"></td>')
body = body.replace('<td><code>[x]</code></td>', '<td style="text-align:center;"><input class="task" type="checkbox" checked></td>')

# Badges: both V1 [CORE]/[MINOR] (Days 1-60) and V2 [P0]-[P3] (Days 61+)
body = re.sub(r'<code>\[CORE: ([^]]+)\]</code>', r'<span class="badge badge-core">CORE: \1</span>', body)
body = re.sub(r'<code>\[MINOR: ([^]]+)\]</code>', r'<span class="badge badge-minor">MINOR: \1</span>', body)
body = re.sub(r'<code>\[(P0[^]]*)\]</code>', r'<span class="badge badge-p0">\1</span>', body)
body = re.sub(r'<code>\[(P1[^]]*)\]</code>', r'<span class="badge badge-p1">\1</span>', body)
body = re.sub(r'<code>\[(P2[^]]*)\]</code>', r'<span class="badge badge-p2">\1</span>', body)
body = re.sub(r'<code>\[(P3[^]]*)\]</code>', r'<span class="badge badge-p3">\1</span>', body)
body = re.sub(r'<strong>\[(EARN ACTION[^]]*)\]:</strong>', r'<span class="badge badge-earn">\1</span>', body)

# GitHub-style alert callouts (handles single & multi-paragraph blockquotes cleanly)
def convert_alert_blockquote(match):
    kind = match.group(1)
    rest = match.group(2)
    cls = f'callout-{kind.lower()}'
    return f'<aside class="callout {cls}"><div class="callout-title">{kind}</div><p>{rest}</aside>'

body = re.sub(
    r'<blockquote>\s*<p>\[!(NOTE|TIP|WARNING|IMPORTANT)\]\s*(.*?)</blockquote>',
    convert_alert_blockquote,
    body,
    flags=re.S,
)

# Split adjacent alerts inside a single blockquote if markdown-it merged them
body = re.sub(
    r'</p>\s*<p>\[!(NOTE|TIP|WARNING|IMPORTANT)\]\s*',
    lambda m: f'</p></aside><aside class="callout callout-{m.group(1).lower()}"><div class="callout-title">{m.group(1)}</div><p>',
    body,
)

# Tag wide tables so A4 print never clips columns
def tag_table(match):
    tbl = match.group(0)
    header_match = re.search(r'<thead>(.*?)</thead>', tbl, flags=re.S)
    cols = len(re.findall(r'<th\b', header_match.group(1))) if header_match else 0
    if cols >= 8:
        return tbl.replace('<table>', '<div class="table-wrap"><table class="wide-table">', 1).replace('</table>', '</table></div>', 1)
    if cols >= 6:
        return tbl.replace('<table>', '<div class="table-wrap"><table class="med-table">', 1).replace('</table>', '</table></div>', 1)
    return tbl.replace('<table>', '<div class="table-wrap"><table>', 1).replace('</table>', '</table></div>', 1)

body = re.sub(r'<table>.*?</table>', tag_table, body, flags=re.S)

# Wrap every Day 1..85 heading section into a styled day card
body = re.sub(
    r'(?ms)(<h5 id="day-(\d+)[^>]*>.*?)(?=<h5 id="day-|<h[1-4][^>]*>|\Z)',
    lambda m: f'<section class="day-card{" day-v2" if int(m.group(2)) >= 61 else ""}" data-day="{m.group(2)}">{m.group(1)}</section>',
    body,
)

css = r'''
@page {
    size: A4 portrait;
    margin: 14mm 12mm 16mm 12mm;
    @bottom-center { content: "Page " counter(page) " of " counter(pages); color: #64748b; font: 8.5pt Arial, sans-serif; }
}
:root {
    --ink: #0f172a; --muted: #475569; --navy: #172554; --blue: #2563eb;
    --cyan: #0891b2; --teal: #0f766e; --gold: #d97706; --paper: #f8fafc;
    --card: #ffffff; --line: #cbd5e1;
}
[data-theme="dark"] {
    --ink: #e2e8f0; --muted: #94a3b8; --navy: #38bdf8; --blue: #60a5fa;
    --cyan: #22d3ee; --teal: #2dd4bf; --gold: #fbbf24; --paper: #0b1120;
    --card: #111827; --line: #334155;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
    margin: 0; color: var(--ink); background: var(--paper);
    font-family: Georgia, "Times New Roman", serif;
    font-size: 10.4pt; line-height: 1.52;
}
.book { max-width: 1240px; margin: auto; background: var(--card); min-height: 100vh; }

/* Cover */
.cover {
    min-height: 700px; padding: 72px 66px; color: #ffffff;
    background: linear-gradient(135deg, #172554 0%, #075985 52%, #047857 100%);
    position: relative; overflow: hidden;
}
.cover:after {
    content: ""; position: absolute; width: 430px; height: 430px; right: -120px; bottom: -170px;
    border: 2px solid rgba(255,255,255,.24); border-radius: 50%;
    box-shadow: 0 0 0 30px rgba(255,255,255,.07), 0 0 0 60px rgba(255,255,255,.04);
}
.cover .kicker { text-transform: uppercase; letter-spacing: .15em; font: 700 9.8pt Arial, sans-serif; color: #a7f3d0; }
.cover h1 { max-width: 780px; margin: 58px 0 18px; color: #ffffff; border: 0; padding: 0; font: 700 38pt Georgia, serif; line-height: 1.07; }
.cover p { max-width: 670px; font-size: 13.8pt; color: #dbeafe; line-height: 1.48; }
.cover .pill-row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 24px; }
.cover .cover-pill { padding: 6px 12px; border-radius: 999px; background: rgba(255,255,255,.15); border: 1px solid rgba(255,255,255,.28); font: 700 8.8pt Arial, sans-serif; color: #ffffff; }
.cover .meta { position: absolute; left: 66px; bottom: 56px; font: 10.5pt Arial, sans-serif; color: #cffafe; line-height: 1.65; }

/* Toolbar */
.toolbar {
    position: sticky; top: 0; z-index: 10; display: flex; gap: 10px; align-items: center;
    flex-wrap: wrap; padding: 11px 18px; background: rgba(255,255,255,.96);
    border-bottom: 1px solid var(--line); font: 9.5pt Arial, sans-serif; backdrop-filter: blur(10px);
}
[data-theme="dark"] .toolbar { background: rgba(15,23,42,.96); }
.search-wrapper {
    display: flex; align-items: center; background: var(--card); border: 1px solid var(--line);
    border-radius: 7px; padding: 2px 6px; flex: 1; min-width: 190px; max-width: 410px;
}
.search-wrapper input { border: 0; outline: 0; flex: 1; padding: 6px 8px; background: transparent; color: var(--ink); font-size: 9.5pt; }
.search-count { font-size: 8.5pt; color: var(--muted); padding: 0 6px; font-weight: 700; white-space: nowrap; }
.search-nav-btn { background: transparent !important; color: var(--navy) !important; border: 0 !important; padding: 4px 6px !important; cursor: pointer; font-size: 9pt; }
.toolbar button { border: 0; border-radius: 6px; padding: 8px 11px; background: var(--navy); color: #fff; cursor: pointer; font: 700 9pt Arial, sans-serif; }
[data-theme="dark"] .toolbar button { color: #0b1120; }
.toolbar-select, .toolbar-toggle { border: 1px solid var(--line); border-radius: 6px; padding: 7px 9px; background: var(--card); color: var(--ink); font: inherit; }
.progress-area { min-width: 170px; flex: 0 1 220px; }
.progress-label { display: block; margin-bottom: 3px; color: var(--ink); font-weight: 700; font-size: 8.5pt; }
.progress-track { height: 7px; overflow: hidden; border-radius: 999px; background: #cbd5e1; }
.progress-fill { display: block; width: 0; height: 100%; background: linear-gradient(90deg, #06b6d4, #2563eb, #059669); transition: width .2s ease; }

/* Content & TOC */
.content { display: grid; grid-template-columns: 255px minmax(0, 1fr); gap: 30px; padding: 28px 30px 64px; }
.toc {
    position: sticky; top: 58px; align-self: start; max-height: calc(100vh - 78px); overflow: auto;
    padding: 15px 16px; background: #f1f5f9; border-left: 4px solid var(--cyan);
    font: 8.6pt Arial, sans-serif; line-height: 1.4;
}
[data-theme="dark"] .toc { background: #1e293b; }
.toc .toctitle { font-weight: 700; font-size: 10pt; color: var(--navy); margin-bottom: 8px; display: block; }
.toc ul { list-style: none; padding-left: 0; margin: 0; }
.toc ul ul { padding-left: 12px; margin-top: 2px; }
.toc a { display: block; padding: 3px 0; color: var(--navy); text-decoration: none; }
.toc a:hover { color: var(--blue); }
main { min-width: 0; }

/* Typography */
h1 { color: var(--navy); font-size: 24pt; line-height: 1.14; border-bottom: 3px solid var(--cyan); padding-bottom: 8px; margin-top: 0; }
h2 {
    margin: 34px 0 14px; padding: 10px 14px; color: var(--navy);
    background: #e0f2fe; border-left: 6px solid var(--blue);
    font-size: 16.5pt; line-height: 1.2; page-break-before: always; break-after: avoid;
}
h2:first-of-type { page-break-before: auto; }
[data-theme="dark"] h2 { background: #172554; }
h3 { margin: 24px 0 10px; color: #075985; font-size: 13.5pt; border-bottom: 1px solid #bae6fd; padding-bottom: 4px; break-after: avoid; }
h4 { margin: 18px 0 8px; color: var(--teal); font-size: 12pt; break-after: avoid; }
h5 { margin: 20px 0 8px; color: var(--navy); font-size: 12.2pt; line-height: 1.28; break-after: avoid; }
h6 { margin: 12px 0 6px; color: #0f3b63; font-size: 10.2pt; break-after: avoid; }
[data-theme="dark"] h3, [data-theme="dark"] h4, [data-theme="dark"] h5, [data-theme="dark"] h6, [data-theme="dark"] strong { color: #bae6fd; }
p, ul, ol { max-width: 86ch; }
strong { color: #0f3b63; }
li { margin: 4px 0; }
hr { border: 0; border-top: 1px solid var(--line); margin: 24px 0; }

/* Day Cards */
.day-card {
    margin: 14px 0 18px; padding: 12px 16px;
    border: 1px solid #e2e8f0; border-left: 4px solid var(--blue);
    border-radius: 6px; background: #ffffff;
    scroll-margin-top: 86px;
}
.day-card.day-v2 {
    border-left: 5px solid var(--teal); background: #fbfdff;
    page-break-inside: avoid; break-inside: avoid;
}
[data-theme="dark"] .day-card { background: #131c2e; border-color: #334155; }
.day-card h5 { margin-top: 0; }

/* Badges */
.badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font: 700 7.6pt Arial, sans-serif; letter-spacing: .02em; vertical-align: middle; margin-left: 4px; }
.badge-core { background: #172554; color: #ffffff; }
.badge-minor { background: #ccfbf1; color: #164e63; border: 1px solid #99f6e4; }
.badge-p0 { background: #dc2626; color: #ffffff; }
.badge-p1 { background: #0284c7; color: #ffffff; }
.badge-p2 { background: #0f766e; color: #ffffff; }
.badge-p3 { background: #475569; color: #ffffff; }
.badge-earn { background: #059669; color: #ffffff; margin-left: 0; margin-right: 6px; }

/* Callouts */
blockquote { margin: 14px 0; padding: 11px 16px; border-left: 5px solid var(--gold); background: #fffbeb; border-radius: 0 6px 6px 0; }
[data-theme="dark"] blockquote { background: #2b2111; }
.callout { margin: 12px 0; padding: 10px 14px; border-left: 5px solid; border-radius: 0 6px 6px 0; font-size: 9.5pt; }
.callout-title { font: 700 8.2pt Arial, sans-serif; letter-spacing: .06em; margin-bottom: 3px; }
.callout-note { background: #ecfeff; border-color: #0891b2; }
.callout-tip { background: #ecfdf5; border-color: #059669; }
.callout-warning { background: #fffbeb; border-color: #d97706; }
.callout-important { background: #eef2ff; border-color: #4f46e5; }
[data-theme="dark"] .callout { background: #1e293b; }

/* Tables */
.table-wrap { width: 100%; overflow-x: auto; margin: 14px 0 20px; }
table {
    border-collapse: collapse; width: 100%; font-size: 8.6pt; line-height: 1.38;
    font-family: Arial, Helvetica, sans-serif; table-layout: auto;
    word-wrap: break-word; overflow-wrap: anywhere;
}
table.med-table { font-size: 7.9pt; }
table.wide-table { font-size: 6.9pt; line-height: 1.3; }
thead { display: table-header-group; }
tr { page-break-inside: avoid; break-inside: avoid; }
th { background: #172554; color: #ffffff; text-align: left; font-weight: 700; }
th, td { border: 1px solid var(--line); padding: 6px 7px; vertical-align: top; }
table.wide-table th, table.wide-table td { padding: 4px 4px; }
tr:nth-child(even) td { background: #f8fafc; }
[data-theme="dark"] td { background: #1e293b; border-color: #475569; }
[data-theme="dark"] tr:nth-child(even) td { background: #151e2e; }

/* Code */
pre { overflow: auto; padding: 12px 14px; background: #0f172a; color: #e2e8f0; border-radius: 6px; font: 8.4pt Consolas, monospace; line-height: 1.4; page-break-inside: avoid; }
code { color: #0f766e; font: .9em Consolas, monospace; }
[data-theme="dark"] code { color: #5eead4; }
pre code { color: inherit; }

/* Checkboxes & Search */
.task-row { cursor: pointer; }
.task { width: 14px; height: 14px; accent-color: var(--cyan); margin: 0 6px 0 0; vertical-align: -2px; }
mark.search-match { background: #fef08a !important; color: #0f172a !important; padding: 1px 2px; border-radius: 2px; }
mark.search-match.active { background: #f97316 !important; color: #fff !important; font-weight: 700; }

/* Print / PDF */
@media print {
    body { background: #ffffff; font-size: 9.3pt; line-height: 1.44; }
    .book { max-width: none; }
    .toolbar, .toc, main > h1:first-child { display: none !important; }
    .content { display: block; padding: 0; }
    .cover { min-height: 256mm; padding: 52px 46px; page-break-after: always; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    .cover .meta { left: 46px; bottom: 44px; }
    h2 { page-break-before: always; break-after: avoid; page-break-after: avoid; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    h2:first-of-type { page-break-before: auto; }
    h3, h4, h5 { break-after: avoid; page-break-after: avoid; }
    .day-card, .callout, blockquote, th, .badge { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    .table-wrap { overflow: visible; }
    pre { white-space: pre-wrap; word-break: break-word; font-size: 7.8pt; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    a { color: inherit; text-decoration: none; }
}
@media (max-width: 820px) {
    .content { display: block; padding: 16px; }
    .toc { position: relative; top: auto; max-height: 260px; margin-bottom: 18px; }
    .cover { min-height: 520px; padding: 38px 24px; }
    .cover h1 { margin-top: 40px; font-size: 28pt; }
    .cover .meta { left: 24px; bottom: 28px; }
}
'''

script = r'''
const checks = [...document.querySelectorAll('.task')];
const key = 'ai-inference-curriculum-checks-v2';
const saved = JSON.parse(localStorage.getItem(key) || '{}');
checks.forEach((box, idx) => {
    box.checked = !!saved[idx];
    box.addEventListener('change', () => {
        saved[idx] = box.checked;
        localStorage.setItem(key, JSON.stringify(saved));
        updateProgress();
    });
});
function updateProgress() {
    const done = checks.filter(x => x.checked).length;
    const pct = checks.length ? Math.round((done / checks.length) * 100) : 0;
    document.querySelector('.progress-label').textContent = `${pct}% Complete (${done} / ${checks.length} Tasks)`;
    document.querySelector('.progress-fill').style.width = `${pct}%`;
}
function resetProgress() {
    localStorage.removeItem(key);
    checks.forEach(x => x.checked = false);
    updateProgress();
}
const themeKey = 'ai-inference-curriculum-theme-v2';
const themeBtn = document.getElementById('theme-toggle');
function setTheme(t) {
    document.documentElement.dataset.theme = t;
    localStorage.setItem(themeKey, t);
    themeBtn.textContent = t === 'dark' ? 'Light' : 'Dark';
}
setTheme(localStorage.getItem(themeKey) || 'light');
themeBtn.addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));

document.getElementById('week-jump').addEventListener('change', (e) => {
    const val = e.target.value;
    if (!val) return;
    const target = [...document.querySelectorAll('main h2, main h3, main h4, main h5')].find(n => n.textContent.toLowerCase().includes(val.toLowerCase()));
    if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    e.target.value = '';
});

let matches = [], idx = -1, timer = null;
const input = document.getElementById('search-input');
const count = document.getElementById('search-count');
const prev = document.getElementById('search-prev');
const next = document.getElementById('search-next');
const clearBtn = document.getElementById('search-clear');

function clearHighlights() {
    document.querySelectorAll('mark.search-match').forEach(m => {
        const p = m.parentNode;
        p.replaceChild(document.createTextNode(m.textContent), m);
        p.normalize();
    });
    matches = []; idx = -1; count.textContent = ''; prev.disabled = true; next.disabled = true;
}
function runSearch(q) {
    clearHighlights();
    q = q.trim();
    if (q.length < 2) return;
    const main = document.querySelector('main');
    const walker = document.createTreeWalker(main, NodeFilter.SHOW_TEXT, {
        acceptNode(n) {
            if (n.parentElement.closest('script, style, pre')) return NodeFilter.FILTER_REJECT;
            return n.nodeValue.toLowerCase().includes(q.toLowerCase()) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP;
        }
    });
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    const rx = new RegExp(`(${q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})`, 'gi');
    nodes.forEach(n => {
        const span = document.createElement('span');
        span.innerHTML = n.nodeValue.replace(rx, '<mark class="search-match">$1</mark>');
        n.parentNode.replaceChild(span, n);
    });
    matches = [...document.querySelectorAll('mark.search-match')];
    if (matches.length) focusMatch(0); else count.textContent = '0/0';
}
function focusMatch(i) {
    matches.forEach(m => m.classList.remove('active'));
    matches[i].classList.add('active');
    matches[i].scrollIntoView({ behavior: 'smooth', block: 'center' });
    idx = i; count.textContent = `${i + 1}/${matches.length}`;
    prev.disabled = false; next.disabled = false;
}
input.addEventListener('input', e => { clearTimeout(timer); timer = setTimeout(() => runSearch(e.target.value), 180); });
input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && matches.length) { e.preventDefault(); focusMatch(e.shiftKey ? (idx - 1 + matches.length) % matches.length : (idx + 1) % matches.length); }
    if (e.key === 'Escape') { input.value = ''; clearHighlights(); }
});
next.addEventListener('click', () => matches.length && focusMatch((idx + 1) % matches.length));
prev.addEventListener('click', () => matches.length && focusMatch((idx - 1 + matches.length) % matches.length));
clearBtn.addEventListener('click', () => { input.value = ''; clearHighlights(); input.focus(); });
updateProgress();
'''

cover = '''
<section class="cover">
    <div class="kicker">Updated Edition (Effective Day 61 &bull; Dec 7, 2026)</div>
    <h1>AI Inference Engineering Curriculum</h1>
    <p>Days 1&ndash;60 Preserved Intact &bull; Day 61+ Commercialization Pivot: First Legitimate Dollar by January 1, 2027, Q1 2027 Expansion &amp; Long-Term AI Inference Specialization.</p>
    <div class="pill-row">
        <span class="cover-pill">Days 1&ndash;60: Completed Base</span>
        <span class="cover-pill">Days 61&ndash;85: Dec 7&ndash;31 First-Dollar Sprint</span>
        <span class="cover-pill">Days 86&ndash;175: Jan&ndash;Mar 2027 Expansion</span>
        <span class="cover-pill">Track 2: GPU / CUDA / Distributed</span>
    </div>
    <div class="meta">
        Primary Service: Private LLM &amp; Resilient AI Gateway Deployment (Ollama/vLLM + FastAPI + LiteLLM + Langfuse + Nginx)<br>
        Backup Service: Scale-to-Zero Serverless Cloud GPUs (Modal &amp; RunPod Serverless)<br>
        Includes First-60-Days Audit, Market Ranking, Portfolio Spec, Pakistan Rails &amp; Dual Progress Tracker
    </div>
</section>
'''

toolbar = '''
<div class="toolbar">
    <div class="search-wrapper">
        <input id="search-input" aria-label="Search curriculum" placeholder="Find in curriculum (e.g. Day 61, LiteLLM, vLLM, Upwork)...">
        <span id="search-count" class="search-count"></span>
        <button id="search-prev" class="search-nav-btn" title="Previous match" disabled>&#9650;</button>
        <button id="search-next" class="search-nav-btn" title="Next match" disabled>&#9660;</button>
        <button id="search-clear" class="search-nav-btn" title="Clear">&#10005;</button>
    </div>
    <select id="week-jump" class="toolbar-select" aria-label="Jump to section">
        <option value="">Jump to Section / Week...</option>
        <option value="Week 1">Week 1 (Days 1-7 - Done)</option>
        <option value="Week 4">Week 4 (KV Cache - Done)</option>
        <option value="Week 5">Week 5 (vLLM - Done)</option>
        <option value="Week 8">Week 8 (FastAPI - Done)</option>
        <option value="Day 60">Day 60 (Last Completed)</option>
        <option value="3B. Day 61 Pivot">★ 3B. Day 61 Commercialization Pivot</option>
        <option value="3C. Commercial Opportunity">3C. Opportunity Ranking &amp; Service</option>
        <option value="3D. First-Dollar Execution">3D. First-Dollar Strategy &amp; PK Rails</option>
        <option value="3E. Primary Portfolio">3E. Portfolio Project Spec</option>
        <option value="Day 61 (Mon, Dec 7)">★ Day 61: Phase 1 Start (Dec 7)</option>
        <option value="Day 67 (Sun, Dec 13)">Day 67: Phase 2 Build (Dec 13)</option>
        <option value="Day 74 (Sun, Dec 20)">Day 74: Phase 3 Productize (Dec 20)</option>
        <option value="Day 80 (Sat, Dec 26)">Day 80: Phase 4 Acquisition (Dec 26)</option>
        <option value="3G. January">3G. Jan-Mar 2027 (Days 86-175)</option>
        <option value="3H. Long-Term">3H. Long-Term AI Inference Transition</option>
        <option value="Track 2">5. Track 2 (C/C++/CUDA/Distributed)</option>
        <option value="9. Interactive First-Dollar">9. First-Dollar Progress Tracker</option>
    </select>
    <button id="theme-toggle" class="toolbar-toggle" type="button">Dark</button>
    <button onclick="window.print()">Print / PDF</button>
    <button onclick="resetProgress()">Reset Checks</button>
    <div class="progress-area" aria-live="polite">
        <span class="progress-label">0% Complete</span>
        <span class="progress-track"><span class="progress-fill"></span></span>
    </div>
</div>
'''

html = (
    f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
    f'<meta name="viewport" content="width=device-width,initial-scale=1">'
    f'<title>AI Inference Engineering Curriculum (Updated from Day 61)</title>'
    f'<style>{css}</style></head><body>'
    f'<div class="book">{cover}{toolbar}'
    f'<div class="content"><nav class="toc" aria-label="Table of contents">{toc_html}</nav>'
    f'<main>{body}</main></div></div>'
    f'<script>{script}</script></body></html>'
)

html_path.write_text(html, encoding='utf-8')
print(f'Wrote {html_path} ({html_path.stat().st_size:,} bytes)')

browser_candidates = [
    shutil.which('msedge'),
    shutil.which('chrome'),
    r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
    r'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
    r'C:\Program Files\Google\Chrome\Application\chrome.exe',
]
browser = next((c for c in browser_candidates if c and Path(c).exists()), None)
if browser:
    print(f'Rendering PDF using: {browser}')
    subprocess.run([
        browser,
        '--headless=new',
        '--disable-gpu',
        '--no-sandbox',
        '--no-pdf-header-footer',
        f'--print-to-pdf={pdf_path}',
        html_path.resolve().as_uri(),
    ], check=True)
    print(f'Wrote {pdf_path} ({pdf_path.stat().st_size:,} bytes)')
else:
    print(f'PDF not generated: Edge/Chrome not found; target is {pdf_path}')
