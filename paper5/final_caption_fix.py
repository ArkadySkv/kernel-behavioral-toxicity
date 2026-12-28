import pathlib
p = pathlib.Path('paper5/main.tex'); s = p.read_text()
def rep(a, b, tag):
    global s
    if a in s: s = s.replace(a, b, 1); print('OK  ', tag)
    else: print('MISS', tag)
rep(r'a measured $+0.407$ multiclass inflation', r'a measured $+0.410$ multiclass inflation', 'intro c4')
rep(r'Clock features inflate the result by $+0.407$.', r'Clock features inflate the result by $+0.410$.', 'tab3 caption')
rep(r'macro-F1 from 0.875 to 0.468 ($\Delta = +0.407$)', r'macro-F1 from 0.885 to 0.475 ($\Delta = +0.410$)', 'fig5 caption')
rep('sets( Fig.', 'sets; Fig.', 'VI-C paren')
rep('at chance (0.511).', 'at chance (0.511)\\footnotemark[2].', 'footnote mark')
rep(r'AUC $0.985 \pm 0.014$).', r'AUC $0.985 \pm 0.014$; d3\_features run, archived protocols in Table~\ref{tab:binary}).', 'fig roc caption')
rep(r'(macro-F1 $= 0.877$).', r'(OOF macro-F1 $= 0.877$; archived naive $= 0.885$, Table~\ref{tab:cwe}).', 'fig cm caption')
p.write_text(s); print('done')
