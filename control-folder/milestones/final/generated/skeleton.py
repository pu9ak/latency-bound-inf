"""Print the first sentence of every paragraph of main.tex, with section headings."""
import re, sys
src = open(sys.argv[1]).read()
src = src[src.index(r"\begin{abstract}"):src.index(r"\bibliographystyle")]
src = re.sub(r"(?m)^\s*%.*$", "", src)
src = re.sub(r"\\begin\{(figure\*?|table)\}.*?\\end\{\1\}", "", src, flags=re.S)
src = re.sub(r"\\begin\{(equation|tabular|enumerate)\}.*?\\end\{\1\}", "", src, flags=re.S)
out = []
for para in re.split(r"\n\s*\n", src):
    p = " ".join(para.split())
    if not p:
        continue
    m = re.match(r"\\(sub)?section\*?\{(.+?)\}", p)
    if m:
        out.append(("\n### " if m.group(1) else "\n## ") + m.group(2))
        p = p[m.end():].strip()
        p = re.sub(r"^\\label\{[^}]*\}\s*", "", p)
        if not p:
            continue
    if p.startswith(r"\begin{abstract}"):
        out.append("\n## Abstract"); p = p[len(r"\begin{abstract}"):].strip()
    if p.startswith(r"\begin{itemize}") or p.startswith(r"\item"):
        continue
    p = re.sub(r"\\label\{[^}]*\}", "", p)
    head = ""
    m = re.match(r"\\head\{(.+?)\}\s*", p)
    if m:
        head = f"**{m.group(1)}** "; p = p[m.end():]
    p = p.replace(r"\fg{}", "Frameglass").replace(r"\fg", "Frameglass")
    p = re.sub(r"~\\cite\{[^}]*\}|\\cite\{[^}]*\}", "", p)
    p = re.sub(r"\\(emph|textbf|texttt|textit)\{([^}]*)\}", r"\2", p)
    p = p.replace("~", " ").replace(r"\,", " ")
    first = re.split(r"(?<=[.?!])\s+(?=[A-Z(])", p, maxsplit=1)[0]
    out.append(f"- {head}{first}")
print("\n".join(out))
