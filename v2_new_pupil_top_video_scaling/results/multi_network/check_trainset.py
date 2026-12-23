"""Lab machine, before any training: assemble the training set of a step exactly as scale_step.py does (same functions),
without creating a shuffle or training, and compare the frame names with a reference list.
    python check_trainset.py <unit> <step> <label_root> "<prior list>" [reference file]"""
import shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "zhiheng_mouse/v2_new_pupil_top_video_scaling/scripts"))
import scale_step as S
import deeplabcut
from deeplabcut.generate_training_dataset.trainingsetmanipulation import merge_annotateddatasets

unit, step, root, prior = sys.argv[1], int(sys.argv[2]), sys.argv[3], [(p.split(":")[0], int(p.split(":")[1])) for p in sys.argv[4].split()]
S.ensure_project([u for u, _ in prior] + [unit])
tn = {}
for u, last in prior:
    tn[u], _ = S.stage(u, last, with_val=False)
tn[unit], val = S.stage(unit, step, with_val=True, label_root=root)
for d in (S.PROJECT / "labeled-data").iterdir():
    if d.is_dir() and d.name not in tn:
        shutil.rmtree(d)
cfg = deeplabcut.auxiliaryfunctions.read_config(str(S.CONFIG))
tsf = Path(deeplabcut.auxiliaryfunctions.get_training_set_folder(cfg))
(S.PROJECT / tsf).mkdir(parents=True, exist_ok=True)
merged = merge_annotateddatasets(cfg, S.PROJECT / tsf)
train = sorted(f"{u}/{n}" for u, ns in tn.items() for n in ns)
print(f"{unit} step {step} ({root}): train {len(train)} ({len(tn[unit])} from this video), val {len(val)}, merged table rows {len(merged)}")
assert len(merged) == len(train) + len(val), "merged table does not match"
out = Path.home() / f"zhiheng_mouse/tools/train_{unit.split('_')[0]}_step{step}_{root}.txt"
out.write_text("\n".join(train) + "\n")
if len(sys.argv) > 5:
    ref = Path(sys.argv[5]).read_text().split()
    print("reference", len(ref), "| identical:", ref == train, "| only here:", len(set(train) - set(ref)), "| only in reference:", len(set(ref) - set(train)))
