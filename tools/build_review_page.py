"""Rebuild the body of the review HTML page from article/x_article.md. Usage: build_review_page.py <review.html>"""
import re, html, sys
X = sys.argv[1]
L = open(X).read().split('\n'); a = next(i for i, l in enumerate(L) if '<article>' in l); z = next(i for i, l in enumerate(L) if '</article>' in l)
md = open('article/x_article.md').read().strip().split('\n\n')
def inl(t):
    t = html.escape(t, quote=False); t = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', t)
    t = re.sub(r'\[(.+?)\]\((https://[^)]+)\)', r'<a href="\2">\1</a>', t); return re.sub(r'(?<![">])(https://[^\s<]+[^\s<.])', r'<a href="\1">\1</a>', t)
body = ['<figure><img src="cover.png" alt="Cover image: for eight models, how much more or less the looped adapter thinks than the same training without a loop" width="2000" height="800"><figcaption><span class="fn">Cover</span> Cover image for the X article (5:2), not part of the body</figcaption></figure>']; toc = []; n = 0; s = 0
for b in md[1:]:
    if b.startswith('## '):
        s += 1; t = b[3:]; toc.append(f'<li><a href="#s{s}">{inl(t)}</a></li>'); body.append(f'<h2 id="s{s}">{inl(t)}</h2>')
    elif b.startswith('!['):
        m = re.match(r'!\[(.*?)\]\((.*?)\)', b); n += 1; wh = (2240, 1260) if m[2] in ('fig0_one_question.png', 'fig2_three_versions.png') else (1920, 1080)
        body.append(f'<figure><img src="{m[2]}" alt="{html.escape(m[1])}" width="{wh[0]}" height="{wh[1]}" loading="lazy"><figcaption><span class="fn">Figure {n}</span> {inl(m[1])}</figcaption></figure>')
    elif b.startswith('- '):
        body.append('<ul>\n' + '\n'.join(f'<li>{inl(x[2:])}</li>' for x in b.split('\n')) + '\n</ul>')
    else: body.append(f'<p>{inl(b)}</p>')
words = len(re.sub(r'!\[.*?\]\(.*?\)', '', '\n'.join(md)).split())
for i in range(a):
    L[i] = re.sub(r'<b>[\d,]+</b> words', f'<b>{words:,}</b> words', L[i]); L[i] = re.sub(r'<b>\d+</b> figures', f'<b>{n}</b> figures', L[i])
    if 'class="toc"' in L[i]: L[i] = re.sub(r'<ol>.*</ol>', '<ol>' + ''.join(toc) + '</ol>', L[i])
open(X, 'w').write('\n'.join(L[:a + 1] + body + L[z:])); print(words, n, s)
