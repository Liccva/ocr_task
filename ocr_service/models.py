import hashlib
import shutil
import sys
import tarfile
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

MODEL_DIR = Path("/opt/ocr-models")
DETECTOR = "PP-OCRv5_mobile_det"
RECOGNIZER = "eslav_PP-OCRv5_mobile_rec"
TABLE_DETECTOR = "PicoDet_layout_1x_table"
TABLE_STRUCTURE = "SLANet_plus"
MODEL_FILES = {
    DETECTOR: (
        "0d63e78e2b680928f6b1747d76a08db6e645efb7",
        {
            "inference.json": "05feef1acb00aa4cd7362b15f7f501fc4f99d7b1fa73c1c871e0c7b1504b0f5c",
            "inference.pdiparams": "afa1820cb16c1fd0dad589d0f8b389139061c1ef6d68019685fd07be997dda5b",
            "inference.yml": "98069072e1b6b37d727fd9d9f11725faa46d6ea0de012f2ed26caea011c37699",
        },
    ),
    RECOGNIZER: (
        "7553801264d3379d8d2e854971989e5e26c22e03",
        {
            "inference.json": "3fb6e2e658f5139ff16e35260de8f0577f106a9505c902e1dfc1f4f1d03cc9cb",
            "inference.pdiparams": "f11057b05d8517868bca505271278973d706600d9dcc184cbcf5c4512091c32b",
            "inference.yml": "025039bac23eb4a308efcefa4d58eab3af440767815c6ba6938468bf6353ee5a",
        },
    ),
    TABLE_DETECTOR: (
        "a85fc8c201fff0db451cde0d6664976fcc05f8ac",
        {
            "inference.json": "354a9ea0b93cc92b95df29ee1ac2f86dc0ee9a5ca16ccf635a60ce25485965fc",
            "inference.pdiparams": "e4c8c1bc39ccd51fb9661fd0b5fc1aee0c8b4772a8c4c013e960be7340610924",
            "inference.yml": "cd4ef81d428bed03c26937df572bad5f1819b3265d2be78da03d7f277317bbf4",
        },
    ),
    TABLE_STRUCTURE: (
        "bae6e5f8c3c4e7da0c0b7639fdf3228fe76184e2",
        {
            "inference.json": "aba91cd956f4a1648b0f89df94c3cf8acaa066b47e2b689d109843b40d8545a2",
            "inference.pdiparams": "012986b0e2bfe90410618bfb4b7cf4fcb6c978caefd84c63c2934f8387b09ab8",
            "inference.yml": "8a6372d3269a6f112fe13a2da7952a84da6e112c10a3146cbb43de5bd01d19fa",
        },
    ),
}


def matches_hash(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def download(url, destination):
    for attempt in range(2):
        try:
            print(f"Downloading {url}", flush=True)
            with urlopen(url, timeout=120) as response, destination.open("wb") as target:
                shutil.copyfileobj(response, target)
                length = response.getheader("Content-Length")
                if length is not None and target.tell() != int(length):
                    raise OSError(f"Incomplete download: received {target.tell()} of {length} bytes")
            return
        except (OSError, HTTPException) as error:
            if attempt:
                raise
            print(f"Retrying download: {error}", file=sys.stderr, flush=True)


def prepare_models(destination=MODEL_DIR):
    cdn = "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0"
    for model, (revision, files) in MODEL_FILES.items():
        target = destination / model
        target.mkdir(parents=True, exist_ok=True)
        missing = {name: digest for name, digest in files.items() if not matches_hash(target / name, digest)}
        if not missing:
            continue
        with TemporaryDirectory(dir=target) as directory:
            staging = Path(directory)
            archive = staging / "model.tar"
            try:
                download(f"{cdn}/{model}_infer.tar", archive)
                with tarfile.open(archive) as source:
                    members = {Path(item.name).name: item for item in source.getmembers() if item.isfile()}
                    for name, digest in missing.items():
                        member = members.get(name)
                        if member is None:
                            raise ValueError(f"{model}: missing {name} in the archive")
                        with source.extractfile(member) as weights, (staging / name).open("wb") as output:
                            shutil.copyfileobj(weights, output)
                        if not matches_hash(staging / name, digest):
                            raise ValueError(f"{model}/{name}: checksum mismatch")
            except (OSError, HTTPException, tarfile.TarError, ValueError) as error:
                print(f"{model}: downloading individual model files after archive failure ({error}).",
                      file=sys.stderr, flush=True)
                for name, digest in missing.items():
                    if not matches_hash(staging / name, digest):
                        url = f"https://huggingface.co/PaddlePaddle/{model}/resolve/{revision}/{name}"
                        download(url, staging / name)
            for name, digest in missing.items():
                path = staging / name
                if not matches_hash(path, digest):
                    raise ValueError(f"{model}/{name}: checksum mismatch")
                path.replace(target / name)


if __name__ == "__main__":
    prepare_models()
