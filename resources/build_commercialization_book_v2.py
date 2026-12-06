from pathlib import Path
import html as html_lib
import re
import shutil
import subprocess
from markdown_it import MarkdownIt

ROOT = Path(__file__).parent
curriculum_md = ROOT / 'AI_ENGINEERING_COMMERCIALIZATION_CURRICULUM_V2.md'
tracker_md = ROOT / 'FIRST_DOLLAR_PROGRESS_TRACKER.md'
html_path = ROOT / 'AI_ENGINEERING_COMMERCIALIZATION_CURRICULUM_V2_BOOK.html'
pdf_path = ROOT / 'AI_ENGINEERING_COMMERCIALIZATION_CURRICULUM_V2_BOOK.pdf'

main_text = curriculum_md.read_text(encoding='utf-8')
tracker_text = tracker_md.read_text(encoding='utf-8')

# Demote tracker top heading to an Appendix H2 section so TOC stays clean
tracker_text = re.sub(
    r'^# First-Dollar Commercialization Progress Tracker.*$',
    '## 10. Appendix: First-Dollar Commercialization Progress Tracker',
    tracker_text,
    count=1,
    flags=re.M,
)
tracker_text = re.sub(r'^## ', '### ', tracker_text, flags=re.M)
tracker_text = re.sub(r'^### (Phase \d+:)', r'#### \1', tracker_text, flags=re.M)

# Strip internal file:// markdown link to tracker since it is embedded as Section 10
main_text = main_text.replace(
    '[`FIRST_DOLLAR_PROGRESS_TRACKER.md`](file:///D:/AI%20Inference%20Engineering/Resources/FIRST_DOLLAR_PROGRESS_TRACKER.md)',
    '`FIRST_DOLLAR_PROGRESS_TRACKER.md` (included below in **Section 10**)',
)

# Turn the H2 subtitle under the H1 into a clean subtitle paragraph so it does not trigger a page break
main_text = re.sub(
    r'^## (First Dollar by January 1, 2027.*)$',
    r'<p class="doc-subtitle">\1</p>',
    main_text,
    count=1,
    flags=re.M,
)

combined = main_text.rstrip() + '\n\n---\n\n' + tracker_text.lstrip()

md = MarkdownIt('commonmark', {'html': True, 'breaks': False, 'typographer': False}).enable('table').enable('strikethrough')
body = md.render(combined)

# Add clean slug IDs to headings and build a crisp nested H2/H3 sidebar TOC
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

body = re.sub(r'<h([1-5])>(.*?)</h\1>', add_heading_id, body, flags=re.S)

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

# Convert markdown task list markers into interactive checkboxes
body = re.sub(r'<li>\s*(?:<p>)?\[ \]\s*', '<li><label class="task-row"><input class="task" type="checkbox"> ', body)
body = re.sub(r'<li>\s*(?:<p>)?\[x\]\s*', '<li><label class="task-row"><input class="task" type="checkbox" checked> ', body)
body = re.sub(r'(<li><label class="task-row"><input[^>]*> .*?)</li>', r'\1</label></li>', body, flags=re.S)

# Convert table cell `[ ]` checkboxes into interactive checkboxes too
body = body.replace('<td><code>[ ]</code></td>', '<td style="text-align:center;"><input class="task" type="checkbox"></td>')
body = body.replace('<td><code>[x]</code></td>', '<td style="text-align:center;"><input class="task" type="checkbox" checked></td>')

# Priority badges [P0 ...], [P1 ...], [P2 ...], [P3 ...]
body = re.sub(r'<code>\[(P0[^]]*)\]</code>', r'<span class="badge badge-p0">\1</span>', body)
body = re.sub(r'<code>\[(P1[^]]*)\]</code>', r'<span class="badge badge-p1">\1</span>', body)
body = re.sub(r'<code>\[(P2[^]]*)\]</code>', r'<span class="badge badge-p2">\1</span>', body)
body = re.sub(r'<code>\[(P3[^]]*)\]</code>', r'<span class="badge badge-p3">\1</span>', body)

# GitHub-style alert callouts
body = re.sub(r'<blockquote>\s*<p>\[!NOTE\]\s*(.*?)</p>\s*</blockquote>', r'<aside class="callout callout-note"><strong>NOTE</strong><br>\1</aside>', body, flags=re.S)
body = re.sub(r'<blockquote>\s*<p>\[!TIP\]\s*(.*?)</p>\s*</blockquote>', r'<aside class="callout callout-tip"><strong>TIP</strong><br>\1</aside>', body, flags=re.S)
body = re.sub(r'<blockquote>\s*<p>\[!WARNING\]\s*(.*?)</p>\s*</blockquote>', r'<aside class="callout callout-warning"><strong>WARNING</strong><br>\1</aside>', body, flags=re.S)
body = re.sub(r'<blockquote>\s*<p>\[!IMPORTANT\]\s*(.*?)</p>\s*</blockquote>', r'<aside class="callout callout-important"><strong>IMPORTANT</strong><br>\1</aside>', body, flags=re.S)
# Handle multi-paragraph IMPORTANT/WARNING callouts
def convert_multi_callout(match):
    kind = match.group(1)
    inner = match.group(2)
    cls = f'callout-{kind.lower()}'
    return f'<aside class="callout {cls}"><div class="callout-title">{kind}</div>{inner}</aside>'

body = re.sub(
    r'<blockquote>\s*<p>\[!(NOTE|TIP|WARNING|IMPORTANT)\]\s*(.*?)</blockquote>',
    lambda m: convert_multi_callout(type('M', (), {'group': lambda _, i: m.group(1) if i == 1 else '<p>' + m.group(2)})()),
    body,
    flags=re.S,
)

# Tag wide tables (>= 7 columns) so print CSS fits them cleanly inside A4 margins
def tag_wide_table(match):
    tbl = match.group(0)
    header_match = re.search(r'<thead>(.*?)</thead>', tbl, flags=re.S)
    cols = len(re.findall(r'<th\b', header_match.group(1))) if header_match else 0
    if cols >= 8:
        return tbl.replace('<table>', '<div class="table-wrap"><table class="wide-table">', 1).replace('</table>', '</table></div>', 1)
    if cols >= 6:
        return tbl.replace('<table>', '<div class="table-wrap"><table class="med-table">', 1).replace('</table>', '</table></div>', 1)
    return tbl.replace('<table>', '<div class="table-wrap"><table>', 1).replace('</table>', '</table></div>', 1)

body = re.sub(r'<table>.*?</table>', tag_wide_table, body, flags=re.S)

# Wrap each December sprint Day 61-85 section into a styled day card
body = re.sub(
    r'(?ms)(<h4 id="day-(\d+)[^>]*>.*?)(?=<h4 id="day-|<h[1-3][^>]*>|\Z)',
    lambda m: f'<section class="day-card" data-day="{m.group(2)}">{m.group(1)}</section>',
    body,
)

css = r'''
@page {
    size: A4 portrait;
    margin: 14mm 12mm 16mm 12mm;
    @bottom-center { content: "Page " counter(page) " of " counter(pages); color: #64748b; font: 8.5pt Arial, sans-serif; }
}
:root {
    --ink: #0f172a; --muted: #475569; --navy: #0f294a; --blue: #1d4ed8;
    --cyan: #0891b2; --teal: #0f766e; --gold: #d97706; --rose: #be123c;
    --paper: #f8fafc; --card: #ffffff; --line: #cbd5e1;
}
[data-theme="dark"] {
    --ink: #e2e8f0; --muted: #94a3b8; --navy: #38bdf8; --blue: #60a5fa;
    --cyan: #22d3ee; --teal: #2dd4bf; --gold: #fbbf24; --rose: #fb7185;
    --paper: #0b1120; --card: #111827; --line: #334155;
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
    min-height: 680px; padding: 68px 64px; color: #ffffff;
    background: linear-gradient(135deg, #0b1f3a 0%, #0f4c5c 52%, #047857 100%);
    position: relative; overflow: hidden;
}
.cover:after {
    content: ""; position: absolute; width: 420px; height: 420px; right: -110px; bottom: -160px;
    border: 2px solid rgba(255,255,255,.22); border-radius: 50%;
    box-shadow: 0 0 0 32px rgba(255,255,255,.06), 0 0 0 64px rgba(255,255,255,.04);
}
.cover .kicker {
    text-transform: uppercase; letter-spacing: .16em;
    font: 700 9.5pt Arial, sans-serif; color: #a7f3d0;
}
.cover h1 {
    max-width: 780px; margin: 56px 0 18px; color: #ffffff; border: 0; padding: 0;
    font: 700 36pt Georgia, serif; line-height: 1.08;
}
.cover p { max-width: 660px; font-size: 13.5pt; color: #d1fae5; line-height: 1.48; }
.cover .pill-row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 26px; }
.cover .cover-pill {
    padding: 6px 12px; border-radius: 999px; background: rgba(255,255,255,.14);
    border: 1px solid rgba(255,255,255,.28); font: 700 9pt Arial, sans-serif; color: #ffffff;
}
.cover .meta {
    position: absolute; left: 64px; bottom: 54px;
    font: 10.5pt Arial, sans-serif; color: #ecfdf5; line-height: 1.6;
}

/* Toolbar */
.toolbar {
    position: sticky; top: 0; z-index: 10; display: flex; gap: 10px; align-items: center;
    flex-wrap: wrap; padding: 11px 18px; background: rgba(255,255,255,.96);
    border-bottom: 1px solid var(--line); font: 9.5pt Arial, sans-serif; backdrop-filter: blur(10px);
}
[data-theme="dark"] .toolbar { background: rgba(15,23,42,.96); }
.search-wrapper {
    display: flex; align-items: center; background: var(--card); border: 1px solid var(--line);
    border-radius: 7px; padding: 2px 6px; flex: 1; min-width: 200px; max-width: 420px;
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
.progress-fill { display: block; width: 0; height: 100%; background: linear-gradient(90deg, #059669, #0891b2, #2563eb); transition: width .2s ease; }

/* Layout */
.content { display: grid; grid-template-columns: 250px minmax(0, 1fr); gap: 30px; padding: 28px 30px 64px; }
.toc {
    position: sticky; top: 58px; align-self: start; max-height: calc(100vh - 78px); overflow: auto;
    padding: 15px 16px; background: #f1f5f9; border-left: 4px solid var(--teal);
    font: 8.8pt Arial, sans-serif; line-height: 1.4;
}
[data-theme="dark"] .toc { background: #1e293b; }
.toc .toctitle { font-weight: 700; font-size: 10pt; color: var(--navy); margin-bottom: 8px; display: block; }
.toc ul { list-style: none; padding-left: 0; margin: 0; }
.toc ul ul { padding-left: 12px; margin-top: 2px; }
.toc a { display: block; padding: 3px 0; color: var(--navy); text-decoration: none; }
.toc a:hover { color: var(--blue); }
main { min-width: 0; }

/* Typography */
h1 { color: var(--navy); font-size: 24pt; line-height: 1.15; border-bottom: 3px solid var(--teal); padding-bottom: 8px; margin-top: 0; }
h2 {
    margin: 34px 0 14px; padding: 10px 14px; color: var(--navy);
    background: #e0f2fe; border-left: 6px solid var(--blue);
    font-size: 16.5pt; line-height: 1.2; page-break-before: always; break-after: avoid;
}
h2:first-of-type { page-break-before: auto; }
[data-theme="dark"] h2 { background: #172554; }
h3 {
    margin: 24px 0 10px; color: #075985; font-size: 13.5pt;
    border-bottom: 1px solid #bae6fd; padding-bottom: 4px; break-after: avoid;
}
h4 { margin: 18px 0 8px; color: var(--teal); font-size: 11.8pt; break-after: avoid; }
[data-theme="dark"] h3, [data-theme="dark"] h4, [data-theme="dark"] strong { color: #bae6fd; }
p, ul, ol { max-width: 86ch; }
strong { color: #0f3b63; }
li { margin: 4px 0; }
hr { border: 0; border-top: 1px solid var(--line); margin: 24px 0; }

/* Day Cards */
.day-card {
    margin: 16px 0 20px; padding: 14px 18px;
    border: 1px solid #cbd5e1; border-left: 5px solid var(--teal);
    border-radius: 6px; background: #fbfdff;
    page-break-inside: avoid; break-inside: avoid;
}
[data-theme="dark"] .day-card { background: #162032; border-color: #334155; }
.day-card h4 { margin-top: 0; color: var(--navy); font-size: 12pt; }
.day-card ul { margin: 8px 0 2px; padding-left: 20px; }

/* Priority Badges */
.badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font: 700 7.8pt Arial, sans-serif; letter-spacing: .02em; vertical-align: middle; margin-left: 4px;
}
.badge-p0 { background: #dc2626; color: #ffffff; }
.badge-p1 { background: #0284c7; color: #ffffff; }
.badge-p2 { background: #0f766e; color: #ffffff; }
.badge-p3 { background: #475569; color: #ffffff; }

/* Callouts & Quotes */
blockquote {
    margin: 14px 0; padding: 11px 16px; border-left: 5px solid var(--gold);
    background: #fffbeb; border-radius: 0 6px 6px 0; page-break-inside: avoid;
}
[data-theme="dark"] blockquote { background: #2b2111; }
.callout {
    margin: 14px 0; padding: 11px 15px; border-left: 5px solid;
    border-radius: 0 7px 7px 0; font-size: 9.6pt;
}
.callout-title { font: 700 8.5pt Arial, sans-serif; letter-spacing: .06em; margin-bottom: 4px; }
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
th { background: #0f294a; color: #ffffff; text-align: left; font-weight: 700; }
th, td { border: 1px solid var(--line); padding: 6px 7px; vertical-align: top; }
table.wide-table th, table.wide-table td { padding: 4px 4px; }
tr:nth-child(even) td { background: #f8fafc; }
[data-theme="dark"] td { background: #1e293b; border-color: #475569; }
[data-theme="dark"] tr:nth-child(even) td { background: #151e2e; }

/* Code */
pre {
    overflow: auto; padding: 12px 14px; background: #0f172a; color: #e2e8f0;
    border-radius: 6px; font: 8.4pt Consolas, "Courier New", monospace;
    line-height: 1.4; page-break-inside: avoid;
}
code { color: #0f766e; font: .9em Consolas, "Courier New", monospace; }
[data-theme="dark"] code { color: #5eead4; }
pre code { color: inherit; }

/* Checkboxes & Search */
.task-row { cursor: pointer; }
.task { width: 14px; height: 14px; accent-color: var(--teal); margin: 0 6px 0 0; vertical-align: -2px; }
mark.search-match { background: #fef08a !important; color: #0f172a !important; padding: 1px 2px; border-radius: 2px; }
mark.search-match.active { background: #f97316 !important; color: #fff !important; font-weight: 700; }

/* Print / PDF */
@media print {
    body { background: #ffffff; font-size: 9.4pt; line-height: 1.44; }
    .book { max-width: none; }
    .toolbar, .toc, main > h1:first-child, main > .doc-subtitle { display: none !important; }
    .content { display: block; padding: 0; }
    .cover { min-height: 256mm; padding: 52px 46px; page-break-after: always; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    .cover .meta { left: 46px; bottom: 44px; }
    h2 { page-break-before: always; break-after: avoid; page-break-after: avoid; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    h2:first-of-type { page-break-before: auto; }
    h3, h4 { break-after: avoid; page-break-after: avoid; }
    .day-card { page-break-inside: avoid; break-inside: avoid; }
    .day-card, .callout, blockquote, th, .badge { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    .table-wrap { overflow: visible; }
    pre { white-space: pre-wrap; word-break: break-word; font-size: 7.8pt; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    a { color: inherit; text-decoration: none; }
}
@media (max-width: 820px) {
    .content { display: block; padding: 16px; }
    .toc { position: relative; top: auto; max-height: 260px; margin-bottom: 18px; }
    .cover { min-height: 520px; padding: 38px 24px; }
    .cover h1 { margin-top: 40px; font-size: 26pt; }
    .cover .meta { left: 24px; bottom: 28px; }
}
'''

script = r'''
const checks = [...document.querySelectorAll('.task')];
const key = 'ai-commercialization-curriculum-v2-checks';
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
    document.querySelector('.progress-label').textContent = `${pct}% Complete (${done} / ${checks.length} Checks)`;
    document.querySelector('.progress-fill').style.width = `${pct}%`;
}
function resetProgress() {
    localStorage.removeItem(key);
    checks.forEach(x => x.checked = false);
    updateProgress();
}
const themeKey = 'ai-commercialization-v2-theme';
const themeBtn = document.getElementById('theme-toggle');
function setTheme(t) {
    document.documentElement.dataset.theme = t;
    localStorage.setItem(themeKey, t);
    themeBtn.textContent = t === 'dark' ? 'Light' : 'Dark';
}
setTheme(localStorage.getItem(themeKey) || 'light');
themeBtn.addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));

document.getElementById('section-jump').addEventListener('change', (e) => {
    const val = e.target.value;
    if (!val) return;
    const target = [...document.querySelectorAll('main h2, main h3')].find(n => n.textContent.toLowerCase().includes(val.toLowerCase()));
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
    <div class="kicker">Commercial Execution Edition &bull; Revised Curriculum V2 (Starting Day 61)</div>
    <h1>AI Engineering Commercialization</h1>
    <p>First Legitimate Dollar by January 1, 2027 &mdash; Then Compound Directly Into Production AI Infrastructure &amp; AI Inference Engineering.</p>
    <div class="pill-row">
        <span class="cover-pill">70% Immediate Commercial Skills</span>
        <span class="cover-pill">20% Portfolio &amp; Client Acquisition</span>
        <span class="cover-pill">10% Inference Foundations</span>
        <span class="cover-pill">Days 61&ndash;175 + Track 2</span>
    </div>
    <div class="meta">
        Preserves Completed Days 1&ndash;60 | Starts Day 61 (Mon, Dec 7, 2026)<br>
        Primary Service: Private LLM &amp; Resilient AI Gateway Deployment | Backup: Serverless Cloud GPUs (Modal &amp; RunPod)<br>
        Includes Complete December 7&ndash;31 First-Dollar Sprint, Q1 2027 Roadmap &amp; Dual Progress Tracker
    </div>
</section>
'''

toolbar = '''
<div class="toolbar">
    <div class="search-wrapper">
        <input id="search-input" aria-label="Search V2 curriculum" placeholder="Search (e.g. Day 61, LiteLLM, Loom, Upwork, NayaPay)...">
        <span id="search-count" class="search-count"></span>
        <button id="search-prev" class="search-nav-btn" title="Previous match" disabled>&#9650;</button>
        <button id="search-next" class="search-nav-btn" title="Next match" disabled>&#9660;</button>
        <button id="search-clear" class="search-nav-btn" title="Clear">&#10005;</button>
    </div>
    <select id="section-jump" class="toolbar-select" aria-label="Jump to section">
        <option value="">Jump to Section...</option>
        <option value="First-60-Days Audit">1. First-60-Days Audit</option>
        <option value="Commercial Opportunity Ranking">2. Opportunity Ranking</option>
        <option value="Primary & Backup Service">3. Service Selection</option>
        <option value="First-Dollar Execution Strategy">4. First-Dollar Strategy &amp; PK Rails</option>
        <option value="Portfolio Project Specification">5. Portfolio Project Spec</option>
        <option value="Phase 1: Skill Acquisition">6A. Phase 1 (Dec 7-12)</option>
        <option value="Phase 2: Build Something">6B. Phase 2 (Dec 13-19)</option>
        <option value="Phase 3: Productize">6C. Phase 3 (Dec 20-25)</option>
        <option value="Phase 4: Client Acquisition">6D. Phase 4 (Dec 26-31)</option>
        <option value="January–March 2027 Roadmap">7. Jan-Mar 2027 Roadmap</option>
        <option value="Long-Term Transition">8. Long-Term AI Inference Path</option>
        <option value="Dual Progress Tracking">9. Scorecards &amp; Change Log</option>
        <option value="Appendix: First-Dollar">10. Interactive Progress Tracker</option>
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
    f'<title>AI Engineering Commercialization Curriculum V2 (Starting Day 61)</title>'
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
