"""Prepare the two DiffTSR training modules locally without modifying DiffTSR."""

import hashlib
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from tola.upstream import difftsr_root  # noqa: E402


def read_source(path: Path, sha256: str) -> str:
    text = path.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != sha256:
        raise SystemExit(f"Unexpected source in {path}. Check the pinned DiffTSR checkout.")
    return text


def write_local(name: str, source: str) -> None:
    path = SRC / "tola" / name
    text = "# Generated from YuzheZhang-1999/DiffTSR with TOLA compatibility changes.\n" + source
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise SystemExit(f"Refusing to overwrite {path}. Move it aside and rerun this script.")
        return
    with path.open("x", encoding="utf-8") as output:
        output.write(text)


def main() -> None:
    try:
        root = difftsr_root() / "train" / "dataset"
    except (FileNotFoundError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    degradation = read_source(
        root / "utils/real_esrgan_bsrgan_degradation.py",
        "354166ff3dffaefc7329e6fc0acc92fb6288e28112fb854690b251b70bfb9af4",
    )
    dataset = read_source(
        root / "DiffTSR_training_dataset.py",
        "7bb76620d8502157ba71a8c68a2075362fb76419e02a07494c60e72bdae59c2e",
    )

    # Recent torchvision and SciPy dropped the original entry points.
    degradation = degradation.replace("torchvision.transforms.functional_tensor", "torchvision.transforms.functional")
    degradation = degradation.replace("scipy.finfo", "np.finfo")
    degradation = degradation.replace("import interp2d", "import RectBivariateSpline")
    for image in ("x", "x[:, :, i]"):
        degradation = degradation.replace(
            f"interp2d(xv, yv, {image})(x1, y1)",
            f"RectBivariateSpline(yv, xv, {image}, kx=1, ky=1)(y1, x1)",
        )

    # Use one alphabet for the dataset and the diffusion model.
    dataset = dataset.replace("sys.path.append('../')\nsys.path.append('../../')\n", "")
    dataset = dataset.replace("train.dataset.utils.real_esrgan_bsrgan_degradation", "._degradation")
    dataset = dataset.replace("train.dataset.utils.alphabets", "model.IDM.utils.alphabets")
    dataset = dataset.replace("import six", "from io import BytesIO").replace("six.BytesIO()", "BytesIO()")
    start = dataset.index("    try:", dataset.index("def read_txt_file_to_int_list"))
    end = dataset.index("class DiffTSR_Training_Dataset")
    dataset = dataset[:start] + '''    with open(file_path, encoding="utf-8") as file:
        return [int(line.strip()) for line in file if line.strip()]


''' + dataset[end:]
    dataset = dataset.replace("sys.exit(0)", 'raise OSError(f"Cannot open LMDB at {self.FudanVI_lmdb_folder}")')

    write_local("_degradation.py", degradation)
    write_local("dataset.py", dataset)
    print("DiffTSR training data modules are ready.")


if __name__ == "__main__":
    main()
