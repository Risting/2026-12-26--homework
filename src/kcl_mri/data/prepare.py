"""Prepare paired axial MRI and render registration checks, one subject per job.

All transforms below use column vectors with x,y,z voxel coordinates and
NIfTI RAS physical coordinates. Cache arrays use z,y,x, with anterior at top.
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw
from skimage.restoration import denoise_nl_means


def load(path):
    import nibabel as nib
    im = nib.as_closest_canonical(nib.load(str(path)))
    data = np.ascontiguousarray(im.get_fdata(dtype=np.float32))
    if data.ndim != 3 or not np.isfinite(data).all():
        raise ValueError(f"Invalid input {path}")
    # Robust scaling used by the similarity metric and denoiser.
    lo, hi = np.percentile(data[::2, ::2, :], [1, 99.9])
    if hi <= lo:
        raise ValueError(f"Constant input {path}")
    data -= lo
    data /= hi-lo
    return data.clip(0, 1, out=data), im.affine


def largest(binary):
    labels, n = ndi.label(binary)
    if not n:
        raise ValueError("Empty foreground")
    return labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])


def foreground(vol):
    """Intensity-based head foreground; NOT a segmented intracranial mask."""
    smooth = ndi.gaussian_filter(vol, (1., 1., .4))
    m = largest(smooth > .22 * np.percentile(smooth[::2, ::2], 98))
    for k in range(m.shape[-1]):
        # Padding avoids erasing foreground adjacent to a field-of-view edge.
        plane = np.pad(m[:, :, k], 3)
        plane = ndi.binary_closing(plane, iterations=2)
        m[:, :, k] = ndi.binary_fill_holes(plane)[3:-3, 3:-3]
    return m


def normalize(v, mask):
    values = v[mask]
    mean, std = float(values.mean()), float(values.std())
    if not np.isfinite(std) or std < 1e-6:
        raise ValueError("Insufficient foreground variation")
    return np.clip((v-mean) / (6*std) + .5, 0, 1).astype('f'), [mean, std]


def warp(v, matrix, shape, order=1):
    return ndi.affine_transform(v, matrix[:3, :3], matrix[:3, 3],
                                output_shape=shape, order=order, prefilter=False)


def low_input(low, al):
    """Derive sampling, intensity and foreground strictly from the low scan."""
    filtered = np.stack([denoise_nl_means(a, patch_size=3, patch_distance=3,
                         h=.035, fast_mode=True, preserve_range=True)
                         for a in low.transpose(2, 0, 1)], axis=2).astype('f')
    m = foreground(filtered)
    norm, stats = normalize(filtered, m)
    spacing = np.linalg.norm(al[:3, :3], axis=0)
    grid = np.diag([1/spacing[0], 1/spacing[1], 1., 1.])
    grid[:2, 3] = np.asarray(ndi.center_of_mass(m))[:2] - 127.5 / spacing[:2]
    shape = (256, 256, low.shape[2])
    roi = warp(m, grid, shape, 0)
    keep = np.flatnonzero(roi.mean(axis=(0, 1)) >= .06)
    if not len(keep):
        raise ValueError("No valid low-field slices")
    x = warp(norm, grid, shape)
    x[~roi] = 0
    return x, roi, keep, grid, filtered, stats


def rigid(l, h, al, ah, constrained=False):
    """Fixed 3T to moving 64mT pull transform by two-resolution MI."""
    cl = (np.array(l.shape)-1)/2
    ch = (np.array(h.shape)-1)/2

    def transform(p):
        mat = np.eye(4)
        rot = Rotation.from_rotvec(np.deg2rad(p[:3])).as_matrix()
        mat[:3, :3] = np.linalg.solve(al[:3, :3], rot @ ah[:3, :3])
        mat[:3, 3] = cl + np.linalg.solve(al[:3, :3], p[3:]) - mat[:3, :3] @ ch
        return mat

    p = np.zeros(6)
    start = transform(p)
    rng = np.random.default_rng(17)
    for sigma, count in [(3, 30000), (1, 60000)]:
        xyz = np.stack([rng.uniform(c-min(c, 85), c+min(c, 85), count) for c in ch])
        fx = ndi.map_coordinates(ndi.gaussian_filter(h, sigma), xyz, order=1)
        ids = (fx*31).astype(np.int32)*32
        mv = ndi.gaussian_filter(l, sigma/np.linalg.norm(al[:3, :3], axis=0))

        def cost(q):
            mat = transform(q)
            coords = mat[:3, :3] @ xyz + mat[:3, 3:4]
            y = ndi.map_coordinates(mv, coords, order=1)
            hist = np.bincount(ids+(y*31).astype(np.int32),
                               minlength=1024).reshape(32, 32)/count
            independent = hist.sum(1)[:, None]*hist.sum(0)[None, :]
            nz = hist > 0
            return -np.dot(hist[nz], np.log(hist[nz]/independent[nz]))

        result = minimize(cost, p, method="Powell",
                          bounds=([(-20,20)]*3+[(-40,40)]*3) if constrained else None,
                          options={"maxiter": 8, "xtol": .12, "ftol": .0007})
        if result.fun < cost(p):
            p = result.x
    if not constrained and np.linalg.norm(p[:3]) > 25:
        return rigid(l, h, al, ah, constrained=True)
    return start, transform(p), p, -cost(np.zeros(6)), -cost(p)


def display(a):
    return (np.clip(a, 0, 1)*255).astype(np.uint8)


def qc_images(folder, name, low, filtered, grid, mask, x, before, after, keep):
    """A contact-sheet row and a full-resolution preprocessing example."""
    dims = x.shape
    raw = warp(low, grid, dims)
    clean = warp(filtered, grid, dims)
    k0, k, k2 = keep[(np.array([.30, .57, .80])*(len(keep)-1)).astype(int)]
    orient = lambda a: a.T[::-1, :]

    def tile(a, b, axis, pos):
        la = orient(np.take(a, pos, axis=axis))
        lb = orient(np.take(b, pos, axis=axis))
        pix = np.stack([la, lb, lb], axis=-1)
        im = Image.fromarray(display(pix))
        if axis != 2:
            im = im.resize((256, dims[2]*5))
            padded = Image.new("RGB", (256, 256))
            padded.paste(im, (0, (256-dims[2]*5)//2))
            im = padded
        return im

    panels = [("Low", raw[:, :, k]), ("Denoised", clean[:, :, k]),
              ("Foreground", mask[:, :, k]), ("Input", x[:, :, k]),
              ("3T registered", after[:, :, k])]
    img = Image.new("RGB", (256*len(panels), 282))
    draw = ImageDraw.Draw(img)
    for i, (label, a) in enumerate(panels):
        img.paste(Image.fromarray(display(orient(a))), (256*i, 23))
        draw.text((256*i+5, 3), label, fill="white")
    img.save(folder / (name+"_stages.png"))
    tiles = [("Initial", tile(x, before, 2, k)),
             ("Aligned", tile(x, after, 2, k)),
             ("Lower", tile(x, after, 2, k0)),
             ("Upper", tile(x, after, 2, k2)),
             ("Coronal", tile(x, after, 1, 128)),
             ("Sagittal", tile(x, after, 0, 128))]
    img = Image.new("RGB", (256*len(tiles), 282))
    draw = ImageDraw.Draw(img)
    for i, (label, im) in enumerate(tiles):
        img.paste(im, (256*i, 23))
        draw.text((256*i+5, 3), name+" "+label, fill="white")
    img.save(folder / (name+"_overlay.png"))


def process(job):
    sub, seq, out, force = job
    sid = sub.name
    cache = out/"cache"/seq/(sid+".npz")
    qc = out/"qc"/seq
    trans = qc/(sid+".json")
    t0 = time.perf_counter()
    paths = []
    for ses in ["HFC", "GE"]:
        matches = list((sub/("ses-"+ses)/"anat").glob(f"*_{seq}w.nii.gz"))
        if len(matches) != 1:
            raise ValueError(f"{sid} {seq} {ses}: {len(matches)} files")
        paths.append(matches[0])
    signature = [hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in paths+[Path(__file__)]]
    if not force and all(p.exists() for p in [cache, trans, qc/(sid+"_overlay.png"),
                                              qc/(sid+"_stages.png")]):
        meta = json.loads(trans.read_text())
        if meta["signature"] == signature:
            return meta["summary"]
    low, al = load(paths[0])
    x, roi, keep, grid, filtered, ls = low_input(low, al)
    high, ah = load(paths[1])
    initial, final, params, mi0, mi1 = rigid(low, high, al, ah)
    hm = foreground(high)
    hnorm, hs = normalize(high, hm)
    hnorm[~hm] = 0
    gh = np.linalg.inv(final) @ grid
    y = warp(hnorm, gh, x.shape)
    before = warp(hnorm, np.linalg.inv(initial) @ grid, x.shape)
    highroi = warp(hm, gh, x.shape, 0)
    coverage = warp(np.ones_like(hm), gh, x.shape, 0)
    valid = roi & coverage
    dice = 2*(highroi & roi).sum()/(highroi.sum()+roi.sum())
    frac = valid.sum()/roi.sum()
    if frac < .90 or dice < .70 or mi1 <= mi0 or np.linalg.norm(params[:3])>25:
        status = "review"
    else:
        status = "ok"
    qc_images(qc, sid, low, filtered, grid, roi, x, before, y, keep)
    def take(a):
        return np.ascontiguousarray(a.transpose(2, 1, 0)[keep, ::-1, :])
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, x=take(x), y=take(y), mask=take(valid).astype(np.uint8), z=keep)
    tmp.replace(cache)
    result = dict(subject=sid, seq=seq, slices=len(keep), mi_initial=round(float(mi0), 5),
                  mi_final=round(float(mi1), 5), foreground_dice=round(float(dice), 5),
                  coverage=round(float(frac), 5), status=status,
                  seconds=round(time.perf_counter()-t0, 2))
    meta = dict(signature=signature, summary=result, low_affine=al.tolist(),
                high_affine=ah.tolist(), low_to_high_RAS_mm=(ah@np.linalg.inv(final)@np.linalg.inv(al)).tolist(),
                high_to_low_voxel=final.tolist(), output_xyz_to_low_voxel=grid.tolist(),
                output_xyz_to_high_voxel=gh.tolist(), rotations_degrees_translations_mm=params.tolist(),
                slice_indices=keep.tolist(), low_mean_std=ls, high_mean_std=hs,
                cache_orientation="z,y,x; reverse y before applying xyz matrices")
    trans.write_text(json.dumps(meta, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", choices=["T1", "T2"], required=True)
    parser.add_argument("--root", type=Path, default=Path("../KCL"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    subs = sorted(p for p in args.root.glob("sub-*") if p.is_dir())[:args.limit]
    if not subs:
        parser.error("No subject directories")
    folder = args.out/"qc"/args.seq
    folder.mkdir(parents=True, exist_ok=True)
    (args.out/"cache"/args.seq).mkdir(parents=True, exist_ok=True)
    jobs = [(s, args.seq, args.out, args.force) for s in subs]
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(process, jobs):
            print(row, flush=True)
            results.append(row)
    with (folder/"summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    for offset in range(0, len(subs), 8):
        group = subs[offset:offset+8]
        contact = Image.new("RGB", (1152, 212*len(group)))
        for i, sub in enumerate(group):
            with Image.open(folder/(sub.name+"_overlay.png")) as img:
                contact.paste(img.resize((1152, 212)), (0, 212*i))
        contact.save(folder/f"contact_{1+offset//8}.png")
    print("TOTAL", len(results), "subjects", sum(r["slices"] for r in results), "slices")


if __name__ == "__main__":
    main()
