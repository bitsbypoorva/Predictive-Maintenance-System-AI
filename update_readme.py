"""Fill the README results and gallery sections from files in docs/.
Nothing is invented: results come from docs/results.json (written by train.py)
and the gallery only lists images that actually exist.

  python src/update_readme.py
"""
import json, os, re


def _replace(text, tag, body):
    pat = re.compile(rf"(<!-- {tag}:START -->).*?(<!-- {tag}:END -->)", re.S)
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(2)}", text)


def results_block(r):
    rc, wc = r["recordings"], r["windows"]
    n, a = r["notes"]["normal"], r["notes"]["abnormal"]
    lines = [
        f"**Dataset:** {sum(rc.values())} recordings (normal: {rc['normal']}, abnormal: {rc['abnormal']}), "
        f"{sum(wc.values())} windows (normal: {wc['normal']}, abnormal: {wc['abnormal']}); "
        f"{r['fs']} Hz sampling, {r['window']}-sample windows, {r['step']}-sample hop.",
        "",
        "**Conditions recorded:**",
        f"- Normal: {'; '.join(n) if n else 'not annotated (use --note when collecting)'}",
        f"- Abnormal: {'; '.join(a) if a else 'not annotated (use --note when collecting)'}",
        "",
        f"**Validation:** {r['folds']}-fold cross-validation grouped by recording "
        "(whole recordings are held out, so overlapping windows never leak between train and test).",
        "",
        "| Class | Precision | Recall | F1 | Windows |",
        "|---|---|---|---|---|",
    ]
    for c in ("normal", "abnormal"):
        m = r["per_class"][c]
        lines.append(f"| {c} | {m['precision']:.3f} | {m['recall']:.3f} | "
                     f"{m['f1-score']:.3f} | {int(m['support'])} |")
    lines += ["", f"**Overall accuracy:** {r['accuracy']:.3f}", "",
              "Top features: " + ", ".join(f"`{n}`" for n, _ in r["top_features"][:5]), ""]
    if os.path.exists("docs/confusion_matrix.png"):
        lines.append("![Confusion matrix](docs/confusion_matrix.png) "
                     "![Feature importance](docs/feature_importance.png)")
    caveat = ("These numbers come from a single rig and a small number of recordings, so they describe "
              "this setup only.")
    if r["accuracy"] >= 0.99:
        caveat += (" Near-perfect scores on a small single-rig dataset mostly mean the two conditions are "
                   "easy to separate; they are not evidence of general performance.")
    lines += ["", f"_{caveat}_"]
    return "\n".join(lines)


def gallery_block():
    items = [("docs/dashboard.png", "Live dashboard"),
             ("docs/signal_comparison.png", "Normal vs abnormal vibration")]
    for ext in ("jpg", "jpeg", "png"):
        items.append((f"docs/setup.{ext}", "Hardware setup"))
    found = [f"![{cap}]({p})" for p, cap in items if os.path.exists(p)]
    return "\n\n".join(found) if found else "_Screenshots appear here once they are added to `docs/`._"


def main(path="README.md"):
    text = open(path, encoding="utf-8").read()
    if os.path.exists("docs/results.json"):
        text = _replace(text, "RESULTS", results_block(json.load(open("docs/results.json"))))
    text = _replace(text, "GALLERY", gallery_block())
    open(path, "w", encoding="utf-8").write(text)
    print(f"Updated {path}")


if __name__ == "__main__":
    main()
