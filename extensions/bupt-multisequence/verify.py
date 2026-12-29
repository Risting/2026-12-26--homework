"""CPU-only audit of the anonymous group-ready extension. Requires only NumPy."""
import csv, json, hashlib, zipfile
from xml.etree import ElementTree as ET
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / "tables" / f"{name}.csv").open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def verify_slides(summary, contrasts):
    """Check both decks without an Office or python-pptx install."""
    with zipfile.ZipFile(HERE / "slides/briefing.pptx") as z:
        names = z.namelist()
        assert len(names) == len(set(names)) and z.testzip() is None
        assert not any(name.startswith(("ppt/media/", "ppt/embeddings/")) for name in names)
        assert not any(b'TargetMode="External"' in z.read(k) for k in names if k.endswith(".rels"))
        pages = [k for k in names if k.startswith("ppt/slides/slide") and k.endswith(".xml")]
        notes = [k for k in names if k.startswith("ppt/notesSlides/notesSlide") and k.endswith(".xml")]
        assert len(pages) == len(notes) == 5
        text = [" ".join(ET.fromstring(z.read(k)).itertext()) for k in pages]
        (end,) = [s for s in text if "KCL 与北邮" in s]
        scores = {r["method"]: float(r["ssim"]) for r in summary}
        for m in ("D", "H2"):
            assert f"{scores[m]:.4f}" in end
        counts = {(r["comparison"], r["metric"]): r["improved"] for r in contrasts}
        assert counts["H2-D", "ssim"] + " 人全部提高" in end
        assert counts["D-B", "ssim"] + " 人提高、" in end
        (fusion,) = [s for s in text if "小组单层 M 的平均 SSIM" in s]
        assert f"{scores['M']:.4f}" in fusion
        assert f"{scores['H2']-scores['M']:.4f}" in fusion
        supplement = {name: z.read(name) for name in pages + notes}
    with zipfile.ZipFile(HERE / "slides/group-16.pptx") as full:
        names = full.namelist()
        assert len(names) == len(set(names)) and full.testzip() is None
        assert not any(b'TargetMode="External"' in full.read(k) for k in names if k.endswith(".rels"))
        for prefix in ("ppt/slides/slide", "ppt/notesSlides/notesSlide"):
            assert sum(k.startswith(prefix) and k.endswith(".xml") for k in names) == 16
        # Both exports come from the same presentation, retaining the same part names.
        assert all(full.read(name) == data for name, data in supplement.items())
    print("Verified all 16 slides and notes, including the five published aggregate slides.")


def verify():
    src = json.loads((HERE / "tables/provenance.json").read_text())
    for f, k in [("protocol.md", "protocol"), ("supplement.md", "supplementary")]:
        assert hashlib.sha256((HERE / f).read_bytes()).hexdigest() == src[k]
    names = [r["method"] for r in read("sample_protocol")]
    assert len(names) == len(set(names)) == 16
    assert max(src["metric_max_abs_error"].values()) < 1e-8
    rows = read("scores")
    d = {(q["participant"], q["method"]): q for q in rows}
    people = sorted(set(k[0] for k in d))
    assert len(people) == 10 and len(d) == len(rows) == 160
    assert all((s, m) in d for s in people for m in names)

    def vector(m, k):
        return np.array([float(d[s, m][k]) for s in people])

    def eq(a, b):
        assert abs(float(a) - float(b)) < 1e-11, (a, b)

    measures = list(rows[0])[2:]
    for r in read("means"):
        for k in measures:
            x = vector(r["method"], k)
            eq(x.mean(), r[k])
            eq(x.std(ddof=1), r[k + "_sd"])
    # The numeric row order is intentionally different from the private work directory.
    # Means, SDs, order statistics and wins are order independent. Small Monte Carlo
    # differences in resampled intervals can result if subjects are reordered.
    contrasts = read("contrasts")
    for row in contrasts:
        c, k = row["comparison"], row["metric"]
        v = lambda m: vector(m, k)
        if c == "interaction":
            x = (v("D") - v("C")) - (v("B") - v("A"))
        else:
            a, b = c.split("-")
            x = v(a) - v(b)
        eq(x.mean(), row["mean"])
        eq(x.std(ddof=1), row["sd"])
        eq(np.median(x), row["median"])
        eq(x.max(), row["max"])
        eq(x.min(), row["min"])
        eq(sum(x > 0), row["increased"])
        eq(sum(x < 0), row["decreased"])
        if row["improved"]:
            eq(sum(x > 0) if k in ("ssim", "psnr") else sum(x < 0), row["improved"])
        assert float(row["ci_low"]) <= float(row["ci_high"])
    base = (HERE / "tables/group_transfer.csv").read_bytes()
    assert hashlib.sha256(base).hexdigest() == "d90e2517d4d83a14b56ad48c61e7abcbebbb3c340caceeeaaf09bb2a570ccc8d"
    official = HERE.parent / "subject-fidelity/tables/transfer.csv"
    if official.exists():
        assert official.read_bytes() == base
    group = {r["method"]: r for r in read("group_transfer")}
    mapping = {"zero": "zero", "scratch": "scratch", "M": "adapt"}
    summary = read("report_summary")
    assert len(summary) == len({r["method"] for r in summary}) == 17
    assert {r["method"] for r in summary} == set(names) | {"scratch"}
    for row in summary:
        m = row["method"]
        assert int(row["n"]) == 10
        for k in ("ssim", "psnr", "mae"):
            target = float(group[mapping[m]][k]) if m in mapping else vector(m, k).mean()
            eq(target, row[k])
            eq(target - float(group["adapt"][k]), row["delta_" + k])
    print("Verified all 17 summary rows using the original team transfer table.")
    verify_slides(summary, contrasts)
    x = vector("D", "ssim") - vector("B", "ssim")
    print(
        f"Verified {len(rows)} participant-method records, {len(contrasts)} paired statistics. D-B SSIM {x.mean():+.6f}, improved {sum(x>0)}/10."
    )


if __name__ == "__main__":
    verify()
