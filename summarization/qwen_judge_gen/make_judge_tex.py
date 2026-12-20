#!/usr/bin/env python3
"""LaTeX tables of the Qwen3.5-9B judge (analysis.json) for results/latex/Summarization_Before_After.tex.
Writes results/latex/judge_before_after.tex (\\input at the end of the report)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "results/latex/judge_before_after.tex"
A = json.load(open(HERE / "analysis.json"))
F, C = A["per_file"], A["comparisons"]
MODELS = [("llama-3-8b", "llama-3-8b (base)"), ("SinLlama_v01", "SinLlama\\_v01"),
          ("SinLlama_wiki_uc_gen_mix", "wiki\\_uc\\_gen\\_mix"), ("SinLlama_instruct_mix", "instruct\\_mix"),
          ("SinLlama_textbook_mix", "textbook\\_mix")]


def cell(f):
    if f not in F:
        return "\\textit{not run}"
    r = F[f]
    return f"{r['overall']:.2f} / {r['faithfulness']:.2f} / {r['coverage']:.2f} / {r['conciseness']:.2f}"


def bold_max(rows):
    """Per table: for each language (Before/After columns 1-2 Sinhala, 4-5 English) and each ' / '-separated score
    position, bold the highest value across all models and both decodings (ties all bold; 'not run' cells skipped)."""
    cells = [r[:-2].strip().split(" & ") for r in rows]
    for cols in ((1, 2), (4, 5)):
        vals = {}
        for ri, c in enumerate(cells):
            for ci in cols:
                try:
                    for k, x in enumerate(c[ci].split(" / ")):
                        vals.setdefault(k, []).append((float(x), ri, ci))
                except (ValueError, IndexError):
                    pass
        for k, v in vals.items():
            top = max(x for x, _, _ in v)
            for x, ri, ci in v:
                if x == top:
                    parts = cells[ri][ci].split(" / ")
                    parts[k] = f"\\textbf{{{parts[k]}}}"
                    cells[ri][ci] = " / ".join(parts)
    return [" & ".join(c) + " \\\\" for c in cells]


def pfmt(p):
    return "$\\le10^{-4}$" if p < 1e-4 else f"{p:.2f}" if p >= 0.01 else f"{p:.3f}"


def delta(a, b, with_p=True):
    for c in C:
        if c["a"] == a and c["b"] == b:
            d, _, p = c["overall"]
            s = f"${'+' if d >= 0 else '-'}${abs(d):.2f}"
            return s + (f" ({pfmt(p)})" if with_p else "")
    return "--"


def table(rows, heading, note=None):
    out = ["\\begin{table}[H]", "\\centering", f"{{\\small\\bfseries {heading}}}\\par\\smallskip", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{lcccccc}", "\\toprule",
           "& \\multicolumn{3}{c}{Sinhala} & \\multicolumn{3}{c}{English} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
           "Model & Before & After & $\\Delta$Overall ($p$) & Before & After & $\\Delta$Overall ($p$) \\\\", "\\midrule"]
    out += bold_max(rows)
    out += ["\\bottomrule", "\\end{tabular}}"]
    if note:
        out += [f"\\par\\smallskip{{\\footnotesize\\raggedright {note}\\par}}"]
    return out + ["\\end{table}", ""]


def row(name, si, en):
    return f"{name} & {si[0]} & {si[1]} & {si[2]} & {en[0]} & {en[1]} & {en[2]} \\\\"


L = ["\\section*{\\large LLM judge (Qwen3.5-9B)}", ""]
CELLS = "Overall / Faithfulness / Coverage / Conciseness"

# fine-tuned M2DS
rows = []
for m, name in MODELS[:4]:
    b = {l: f"finetuned_m2ds_{l}_{m}_reported_no-penalty" for l in ("sinhala", "english")}
    a = {l: f"finetuned_m2ds_{l}_{m}_retrained_with-penalty" for l in ("sinhala", "english")}
    rows.append(row(name, (cell(b["sinhala"]), cell(a["sinhala"]), delta(a["sinhala"], b["sinhala"])),
                    (cell(b["english"]), cell(a["english"]), delta(a["english"], b["english"]))))
L += table(rows, f"Fine-tuned M2DS --- judge: {CELLS}")

# flags table for fine-tuned M2DS
fl = ["\\begin{table}[H]", "\\centering", "{\\small\\bfseries Fine-tuned M2DS --- judge flags, before $\\to$ after (\\%)}\\par\\smallskip",
      "\\small", "\\begin{tabular}{lcccccc}", "\\toprule",
      "& \\multicolumn{3}{c}{Sinhala} & \\multicolumn{2}{c}{English} \\\\",
      "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
      "Model & Repetition \\% & Hallucination \\% & Same adapter $\\Delta$Overall ($p$) & Repetition \\% & Hallucination \\% \\\\", "\\midrule"]
for m, name in MODELS[:4]:
    def fr(l, k):
        b, a = F[f"finetuned_m2ds_{l}_{m}_reported_no-penalty"], F[f"finetuned_m2ds_{l}_{m}_retrained_with-penalty"]
        return f"{b[k + '_pct']:.0f} $\\to$ {a[k + '_pct']:.0f}"
    same = delta(f"finetuned_m2ds_sinhala_{m}_retrained_with-penalty", f"finetuned_m2ds_sinhala_{m}_retrained_no-penalty")
    fl.append(f"{name} & {fr('sinhala', 'repetition')} & {fr('sinhala', 'hallucination')} & {same} & "
              f"{fr('english', 'repetition')} & {fr('english', 'hallucination')} \\\\")
fl += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
L += fl

# fine-tuned XL-Sum
rows = []
for m, name in MODELS[:4]:
    b = {l: f"finetuned_xlsum_{l}_{m}_reported_no-penalty" for l in ("sinhala", "english")}
    a = {l: f"finetuned_xlsum_{l}_{m}_same-adapter_with-penalty" for l in ("sinhala", "english")}
    rows.append(row(name, (cell(b["sinhala"]), cell(a["sinhala"]), delta(a["sinhala"], b["sinhala"])),
                    (cell(b["english"]), cell(a["english"]), delta(a["english"], b["english"]))))
xs = {l: next(c for c in C if c["a"] == f"finetuned_xlsum_{l}_SinLlama_instruct_mix_same-adapter_with-penalty")["overall"]
      for l in ("sinhala", "english")}
xs_note = ("Note: only instruct\\_mix was re-decoded with the penalty on XL-Sum. Its before and after were almost the same "
           f"($\\Delta$Overall Sinhala ${xs['sinhala'][0]:+.2f}$, $p={xs['sinhala'][2]:.2f}$; English ${xs['english'][0]:+.2f}$, "
           f"$p={xs['english'][2]:.2f}$), so the other models were not re-run.")
L += table(rows, f"Fine-tuned XL-Sum --- judge: {CELLS}", xs_note)

# 1-shot
for task, lab in [("m2ds", "M2DS"), ("xlsum", "XL-Sum")]:
    rows = []
    for m, name in MODELS[:4]:
        hw = "a40" if task == "xlsum" and m in ("llama-3-8b", "SinLlama_v01") else "lab-4070ti"
        cells = []
        for l in ("sinhala", "english"):
            b, a = f"oneshot100_{task}_{l}_{m}_no-penalty_{hw}", f"oneshot100_{task}_{l}_{m}_with-penalty_{hw}"
            cells.append((cell(b), cell(a), delta(a, b)))
        rows.append(row(name + (" (A40)" if hw == "a40" else ""), *cells))
    L += table(rows, f"1-shot {lab} --- judge: {CELLS}")

OUT.write_text("\n".join(L), encoding="utf-8")
print("wrote", OUT)
