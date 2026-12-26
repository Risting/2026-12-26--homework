"""Generate normalized axial slices from one low-field NIfTI, without a 3T scan."""

import argparse
from pathlib import Path

import numpy as np
import torch

from kcl_mri.data.prepare import load, low_input
from kcl_mri.models import UNet


def pixel_transforms(low_affine, grid, z):
    """For each saved slice, map a homogeneous (column, row, 1) into RAS millimeters."""
    result = np.zeros((len(z), 4, 3), dtype=np.float64)
    result[:, 0, 0] = 1
    result[:, 1, 1] = -1
    result[:, 1, 2] = 255  # cached anterior-at-top images reverse the canonical y axis
    result[:, 2, 2] = z
    result[:, 3, 2] = 1
    return low_affine @ grid @ result


def prepare_low(path):
    """Reproduce cache x and z solely from low-field data, even with a sparse z index."""
    volume, affine = load(path)
    x, _, z, grid, _, stats = low_input(volume, affine)
    images = np.ascontiguousarray(x.transpose(2, 1, 0)[z, ::-1, :])
    meta = dict(z=z, low_affine=affine, low_shape_xyz=np.asarray(volume.shape),
                output_xyz_to_low_voxel=grid, low_mean_std=np.asarray(stats),
                pixel_to_ras_mm=pixel_transforms(affine, grid, z),
                orientation="pred[i,row,col] -> pixel_to_ras_mm[i] @ [col,row,1]; "
                            "z[i] indexes the canonical low-field NIfTI")
    return images, meta


def restore(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = UNet()
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), str(state.get("stage", "")), int(state["epoch"])


@torch.inference_mode()
def predict(model, images, device):
    data = torch.from_numpy(images[:, None])
    pred = torch.cat([model(batch.to(device)).cpu() for batch in data.split(4)])[:, 0].numpy()
    if not np.isfinite(pred).all():
        raise FloatingPointError("Nonfinite prediction")
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--low", type=Path, required=True, help="Single axial low-field NIfTI")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Generator checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="New NPZ file")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".npz" or args.out.exists():
        parser.error("--out must be a new .npz path")
    torch.set_num_threads(3)
    model, stage, epoch = restore(args.checkpoint, args.device)
    images, meta = prepare_low(args.low)
    pred = predict(model, images, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez(f, pred=pred, stage=stage, epoch=epoch, **meta)
    print(f"Saved {pred.shape} normalized synthetic slices to {args.out}")


if __name__ == "__main__":
    main()
