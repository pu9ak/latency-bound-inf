"""Rebuild the two frame-0 flame graphs from the November 30 Frameglass capture."""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAPTURE = HERE.parents[2] / "results/2026-11-30-preflight-and-partition-checks/profile-s4-n1-6sm/bundle.json"
bundle = json.loads(CAPTURE.read_text())
columns = bundle["kernels"]
durations = Counter()
for frame, stream, kernel, duration in zip(*(columns[k] for k in ("frame", "stream", "name", "dur_us"))):
    if frame == 0:
        name = bundle["names"][kernel]
        durations[(bundle["streams"][str(stream)], name["family"], name["short"])] += duration


def draw(filename, stream=None):
    paths = {path if stream is None else path[1:]: value for path, value in durations.items()
             if stream is None or path[0] == stream}
    total = sum(paths.values())
    lines = [r"\begin{tikzpicture}[x=1in,y=.80in]"]
    labels = {
        "vision encoder": "Vision encoder",
        "attention": "Attention",
        "flash_attn_tile": r"flash\_attn\_tile",
        "matmul": "Matrix multiply",
        "mul_mat_q": r"mul\_mat\_q",
        "mul_mat_vec_q": r"mul\_mat\_vec\_q",
    }

    def block(prefix, left, bottom, width, label):
        key = prefix[-1] if prefix else None
        dominant = all(part in labels for part in prefix)
        fill = ["navy", "teal", "teal!85!black", "teal!70!black"][bottom] if dominant else "ink!19"
        lines.append(fr"\fill[{fill},draw=white,line width=1pt] ({left:.5f},{bottom}) rectangle +({width:.5f},1);")
        if not prefix or (dominant and width >= max(3.0, .28 * len(key))):
            title = labels[key] if prefix else label
            lines.append(fr"\node[anchor=center,inner sep=0pt,text=white,font=\fontsize{{38}}{{41}}\selectfont\bfseries] at ({left+width/2:.5f},{bottom+.5}) {{{title}}};")
        children = Counter()
        for path, value in paths.items():
            if path[:len(prefix)] == prefix and len(path) > len(prefix):
                children[path[len(prefix)]] += value
        for child, value in children.most_common():
            span = 15.8 * value / total
            block(prefix + (child,), left, bottom + 1, span, child)
            left += span

    block((), 0, 0, 15.8, f"{(stream or 'Frame 0').capitalize()} / {total / 1e6:.2f} s")
    lines.append(r"\end{tikzpicture}")
    (HERE / filename).write_text("\n".join(lines) + "\n")


draw("frame-flame.tex")
draw("language-flame.tex", "language model")
