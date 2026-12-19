"""Train a Random Forest on recorded windows and write real results to docs/.

Cross-validation is grouped by recording (StratifiedGroupKFold) so overlapping
windows from one recording never appear in both train and test. After training,
docs/results.json, docs/confusion_matrix.png, docs/feature_importance.png are
written and the README results section is updated automatically.
"""
import glob, json, os
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix
from config import MODEL_PATH, FS, WINDOW, STEP
from features import windowize, feature_names

X, y, groups = [], [], []
notes = {"normal": set(), "abnormal": set()}
rec_count = {"normal": 0, "abnormal": 0}
files = sorted(glob.glob("data/raw/*.csv"))
if not files:
    raise SystemExit("No data in data/raw/. Run collect_data.py first.")

for gi, path in enumerate(files):
    name = "normal" if os.path.basename(path).startswith("normal") else "abnormal"
    rec_count[name] += 1
    meta = path[:-4] + ".json"
    if os.path.exists(meta):
        note = json.load(open(meta)).get("note", "").strip()
        if note:
            notes[name].add(note)
    feats = windowize(pd.read_csv(path)[["x", "y", "z"]].values)
    X.append(feats)
    y += [0 if name == "normal" else 1] * len(feats)
    groups += [gi] * len(feats)
X, y, groups = np.vstack(X), np.array(y), np.array(groups)
win_count = {"normal": int(np.sum(y == 0)), "abnormal": int(np.sum(y == 1))}
print(f"{len(files)} recordings {rec_count}, windows {win_count}")

if min(rec_count.values()) < 2:
    raise SystemExit("Record at least 2 recordings per class (3+ recommended) so that "
                     "validation can hold out whole recordings.")
if min(rec_count.values()) < 3:
    print("NOTE: fewer than 3 recordings per class; validation will be weak.")

clf = RandomForestClassifier(n_estimators=200, random_state=42,
                             class_weight="balanced", n_jobs=-1)
k = min(5, min(rec_count.values()))
cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42)
pred = cross_val_predict(clf, X, y, groups=groups, cv=cv)
rep = classification_report(y, pred, target_names=["normal", "abnormal"], output_dict=True)
cm = confusion_matrix(y, pred)
print("\nGrouped cross-validation results:")
print(classification_report(y, pred, target_names=["normal", "abnormal"]))
print("Confusion matrix:\n", cm)

clf.fit(X, y)
os.makedirs("models", exist_ok=True)
os.makedirs("docs", exist_ok=True)
joblib.dump(clf, MODEL_PATH)
print(f"\nModel saved to {MODEL_PATH}")

imp = sorted(zip(feature_names(), clf.feature_importances_), key=lambda t: -t[1])[:10]
print("Top features:")
for n_, v in imp[:8]:
    print(f"  {n_:20s} {v:.3f}")

fig, ax = plt.subplots(figsize=(4.2, 3.8))
ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, str(v), ha="center", va="center",
            color="white" if v > cm.max() / 2 else "black", fontsize=14)
ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["normal", "abnormal"],
       yticklabels=["normal", "abnormal"], xlabel="Predicted", ylabel="Actual",
       title="Confusion matrix (grouped CV)")
fig.tight_layout(); fig.savefig("docs/confusion_matrix.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.barh([n for n, _ in imp][::-1], [v for _, v in imp][::-1], color="#1f3a5f")
ax.set(title="Top 10 feature importances", xlabel="Importance")
fig.tight_layout(); fig.savefig("docs/feature_importance.png", dpi=150); plt.close(fig)

json.dump({
    "recordings": rec_count, "windows": win_count, "folds": k,
    "fs": FS, "window": WINDOW, "step": STEP,
    "accuracy": rep["accuracy"],
    "per_class": {c: {m: rep[c][m] for m in ("precision", "recall", "f1-score", "support")}
                  for c in ("normal", "abnormal")},
    "confusion": cm.tolist(),
    "top_features": [(n, float(v)) for n, v in imp],
    "notes": {k_: sorted(v) for k_, v in notes.items()},
}, open("docs/results.json", "w"), indent=2)

try:
    import update_readme
    update_readme.main()
except Exception as e:  # README update is optional
    print("README not updated:", e)
