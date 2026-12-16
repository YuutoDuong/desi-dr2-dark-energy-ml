"""Stage 3 downloads: the full CMB data DESI used, and the older set Ong et al. used.

  archives -> data/raw/archives/ as received; each is unpacked into its own folder
  Planck   -> data/raw/cobaya_packages/data/<folder>/ (the layout Cobaya's installer creates, with its version.dat)
  ACT      -> data/raw/cobaya_packages/data/ACT_dr6_likelihood/ (where its own code looks for it)

Planck 2018 lensing comes from the pinned tag of its repository. Sizes must equal the ones listed below. Adds path, bytes, SHA-256, source and time to data/raw/MANIFEST.tsv.
Run:  python -I scripts/00_download_cmb.py
"""
import hashlib
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

NATIVE = "https://github.com/CobayaSampler/planck_native_data/releases/download/v1/"
ARCHIVES = [                                                  # file, source, expected size in MB, unpack into
    ("CamSpec_NPIPE.zip", NATIVE, 85.4, "planck_NPIPE_CamSpec"),
    ("planck_2018_lowT.zip", NATIVE, 5.5, "planck_2018_lowT_native"),
    ("planck_2018_lowE.zip", NATIVE, 0.8, "planck_2018_lowE_native"),
    ("CamSpec2021.zip", NATIVE, 85.4, "planck_2018_CamSpec2021"),
    ("ACT_dr6_likelihood_v1.2.tgz", "https://lambda.gsfc.nasa.gov/data/suborbital/ACT/ACT_dr6/likelihood/data/", 361.3, None),
]
SUPP, TAG = "CobayaSampler/planck_supp_data_and_covmats", "v2.1"
STORE = paths.DATA_RAW / "archives"
ACT = paths.PACKAGES / "data" / "ACT_dr6_likelihood"
MANIFEST = paths.DATA_RAW / "MANIFEST.tsv"


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=60)


def fetch(url, out, tries=4):
    """Download to out (through a .part file); returns bytes and SHA-256."""
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    for k in range(tries):
        try:
            sha, n = hashlib.sha256(), 0
            with get(url) as r, open(part, "wb") as f:
                size = r.headers.get("Content-Length")
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    sha.update(chunk)
                    n += len(chunk)
            if size is not None and int(size) != n:
                raise OSError(f"{n} bytes instead of {size}")
            part.replace(out)
            return n, sha.hexdigest()
        except OSError as e:
            print(f"  try {k + 1}: {e}", flush=True)
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"cannot download {url}")


def record(rows):
    with open(MANIFEST, "a", encoding="utf-8", newline="\n") as f:
        for path, n, sha, url in rows:
            f.write(f"{path.relative_to(paths.DATA_RAW).as_posix()}\t{n}\t{sha}\t{url}\t"
                    f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")


def unpack(archive, folder):
    """Into a new folder, refusing names that would leave it."""
    if folder.exists():
        raise RuntimeError(f"{folder} exists already")
    folder.mkdir(parents=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if not (folder / name).resolve().is_relative_to(folder.resolve()):
                    raise RuntimeError(f"unsafe name {name}")
            z.extractall(folder)
    else:
        with tarfile.open(archive) as t:
            t.extractall(folder, filter="data")
    files = [p for p in folder.rglob("*") if p.is_file()]
    print(f"  unpacked {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB -> {folder}", flush=True)


def main():
    done = {line.split("\t")[0] for line in MANIFEST.read_text(encoding="utf-8").splitlines()}
    for name, base, mb, folder in ARCHIVES:
        out = STORE / name
        if f"archives/{name}" not in done:
            t0 = time.time()
            with get(base + name) as r:                        # size first: stop if it is not what is expected
                size = int(r.headers["Content-Length"])
            if abs(size / 1e6 - mb) > 0.06:
                raise RuntimeError(f"{name}: {size / 1e6:.2f} MB on the server, {mb} MB expected")
            n, sha = fetch(base + name, out)
            record([(out, n, sha, base + name)])
            print(f"{name}: {n} bytes in {time.time() - t0:.0f} s, sha256 {sha}", flush=True)
        target = ACT if folder is None else paths.PACKAGES / "data" / folder
        if not target.exists():
            unpack(out, target)
            if folder is not None:
                (target / "version.dat").write_text("v1", encoding="utf-8")

    # the 167 files of lensing/2018 at the pinned tag, by a shallow sparse checkout (git checks every file's hash itself;
    # the listing through GitHub's API, used at first, had reached its hourly limit for anonymous requests)
    root = paths.PACKAGES / "data" / "planck_supp_data_and_covmats"
    if not root.exists():
        clone = paths.TMP / "planck_supp_clone"
        shutil.rmtree(clone, ignore_errors=True)
        git = ["git", "-c", "core.autocrlf=false", "-c", "advice.detachedHead=false"]
        subprocess.run(git + ["clone", "--depth", "1", "--branch", TAG, "--filter=blob:none", "--no-checkout",
                              f"https://github.com/{SUPP}", str(clone)], check=True)
        subprocess.run(git + ["-C", str(clone), "sparse-checkout", "set", "--no-cone", "/lensing/2018/"], check=True)
        subprocess.run(git + ["-C", str(clone), "checkout", TAG], check=True)
        files = sorted(p for p in (clone / "lensing" / "2018").rglob("*") if p.is_file())
        total = sum(p.stat().st_size for p in files)
        print(f"Planck 2018 lensing: {len(files)} files, {total / 1e6:.2f} MB", flush=True)
        if len(files) != 167 or abs(total / 1e6 - 5.4) > 0.06:
            raise RuntimeError("not the 167 files of 5.4 MB that were expected")
        shutil.copytree(clone / "lensing", root / "lensing")
        (root / "version.dat").write_text(TAG, encoding="utf-8")
        rows = []
        for p in files:
            rel, out = p.relative_to(clone).as_posix(), root / p.relative_to(clone)
            body = out.read_bytes()
            rows.append((out, len(body), hashlib.sha256(body).hexdigest(),
                         f"https://raw.githubusercontent.com/{SUPP}/{TAG}/{urllib.parse.quote(rel)}"))
        record(rows)
        shutil.rmtree(clone, ignore_errors=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
