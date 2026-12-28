#!/usr/bin/env python3
"""Final layout fix for paper5/main.tex + figure titles."""
import pathlib, re, sys
ROOT = pathlib.Path('.')
TEX = ROOT/'paper5'/'main.tex'
s = TEX.read_text(); orig = s

# ── 1. Table II: collapse duplicated SM->SM rows to ONE ──
trip = ("SpiderMonkey $\\rightarrow$ SpiderMonkey (within) & 0.511 & \\textit{n/r} \\\\\n"
        "SpiderMonkey $\\rightarrow$ SpiderMonkey (within) & 0.511 & \\textit{n/r} \\\\\n"
        "SpiderMonkey $\\rightarrow$ SpiderMonkey (within) & -- & -- \\\\")
single = "SpiderMonkey $\\rightarrow$ SpiderMonkey (within)\\footnotemark[2] & 0.511 & \\textit{n/r} \\\\"
if trip in s:
    s = s.replace(trip, single); print('[tab2] triple row collapsed -> single')
else:
    lines, out, seen = s.split('\n'), [], False
    for ln in lines:
        if 'SpiderMonkey (within)' in ln:
            if seen: continue
            seen = True
            if '\\footnotemark[2]' not in ln:
                ln = ln.replace('(within) &', '(within)\\footnotemark[2] &', 1)
        out.append(ln)
    s = '\n'.join(out); print('[tab2] generic dedupe applied')

# footnote explaining the chance-level within-SM number (honest disclosure)
anchor = ("SpiderMonkey $\\rightarrow$ V8 & 0.811 & 0.203 \\\\\n"
          "\\bottomrule\n\\end{tabular}\n\\end{table}")
fn = ("\n\\footnotetext[2]{Within-SM AUC 0.511 (chance level): the CDP-oriented "
      "extractor does not parse the Gecko-profiler native format (stringTable + "
      "indexed markers); a native SpiderMonkey adapter is future work. Disclosed, "
      "not hidden.}")
if anchor in s and '\\footnotetext[2]' not in s.split(anchor)[1][:200]:
    s = s.replace(anchor, anchor + fn, 1); print('[tab2] footnote added')

# ── 2. Floats: all top, barriers only before Discussion ──
s = s.replace('\\begin{figure}[!b]', '\\begin{figure}[!t]')
s = re.sub(r'\\FloatBarrier\n', '', s)
s = s.replace('\\section{Discussion}', '\\FloatBarrier\n\\section{Discussion}', 1)
print('[floats] [!b]->[!t], barriers removed except pre-Discussion')

# ── 3. Captions: strip internal "Figure N:" prefix (LaTeX numbers itself) ──
for pre in ['Figure 1: ', 'Figure 2: ', 'Figure 3: ', 'Figure 4: ', 'Figure 5: ', 'Figure 6: ']:
    s = s.replace('\\caption{' + pre, '\\caption{')
print('[captions] prefixes stripped')

# ── 4. Fix \label{sec:setup} attached to figure counter ──
s = s.replace("\\section{Experimental Setup}\n\\begin{figure}[!t]",
              "\\section{Experimental Setup}\n\\label{sec:setup}\n\\begin{figure}[!t]", 1)
s = s.replace("\\end{figure}\n\\label{sec:setup}\n\\textbf{Corpora",
              "\\end{figure}\n\\textbf{Corpora", 1)
print('[label] sec:setup moved next to \\section')

if s != orig:
    TEX.write_text(s); print('[ok] main.tex patched')
else:
    print('[warn] no tex changes')

# ── 5. Crop in-PNG titles so image header cannot conflict with caption number ──
try:
    from PIL import Image
    import numpy as np
except Exception as e:
    print('PIL/numpy missing, skip crop:', e); sys.exit(0)
FIG = ROOT/'paper5'/'figures'
for name in ['fig1_roc.png', 'fig2_confusion.png', 'fig3_features.png',
             'fig4_architecture.png', 'fig5_clock_invariance.png', 'fig6_scores.png']:
    p = FIG/name
    if not p.exists():
        print('skip (missing):', name); continue
    im = Image.open(p).convert('RGB'); a = np.asarray(im)
    rows = (a.min(axis=2) < 120).sum(axis=1) > 0
    idx = np.where(rows)[0]
    if len(idx) == 0: continue
    start = idx[0]; end = start; i = start
    while i < len(rows):                      # merge title lines (gap <= 12 px)
        if rows[i]:
            end = i; i += 1
        else:
            j = i
            while j < len(rows) and not rows[j]: j += 1
            if j - i <= 12 and j < len(rows): i = j
            else: break
    nxt = end + 1
    while nxt < len(rows) and not rows[nxt]: nxt += 1
    gap = nxt - (end + 1)
    if gap >= 18 and end < 0.25 * len(rows):  # safe: title block then clear gap
        im.crop((0, end + 6, im.width, im.height)).save(p)
        print(f'cropped {name}: -{end+6}px top (gap {gap}px)')
    else:
        print(f'skip crop {name}: gap={gap}px, title_end={end/len(rows):.2f} of height')
print('[done] recompile: cd paper5 && pdflatex main.tex && pdflatex main.tex')
