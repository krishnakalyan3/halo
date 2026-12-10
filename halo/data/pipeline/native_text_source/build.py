"""Build the optional ID encoder from the exact Oniguruma sources shipped with the matching Tokenizers release."""

import hashlib
import os
import re
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows has no flock or fork workers.
    fcntl = None

_CRATE = "onig_sys-69.9.3.crate"
_PREFIX = "onig_sys-69.9.3/"
_CRATE_SHA256 = "1e68317604e77e53b85896388e1a803c1d21b74c899ec9e5e1112db90735edd7"


def _compile(arguments: list[str | Path]) -> None:
    subprocess.run(arguments, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _build(directory: Path, workers: int) -> Path:
    assets = Path(__file__).parent
    crate = assets / _CRATE
    if hashlib.sha256(crate.read_bytes()).hexdigest() != _CRATE_SHA256:
        raise ValueError("Oniguruma archive checksum differs")
    with tarfile.open(crate) as archive:
        members = [
            m
            for m in archive.getmembers()
            if m.name.startswith(_PREFIX + "oniguruma/src/") and (m.isfile() or m.isdir())
        ]
        archive.extractall(directory, members, filter="data")
        upstream_build = archive.extractfile(_PREFIX + "build.rs").read().decode()

    # Use the crate's Unix config and translation units. The caller already checked Linux LP64.
    config = re.search(r'"(\s*#define HAVE_PROTOTYPES.*?SIZEOF_LONG_LONG 8\s*)"', upstream_build, re.S)
    sources = upstream_build.partition("let files = [")[2].partition("];")[0]
    names = re.findall(r'"(\w+\.c)"', sources)
    if not config or len(names) != 48 or len(set(names)) != len(names):
        raise ValueError("Unsupported Oniguruma source manifest")
    (directory / "config.h").write_text(config[1].replace("{0}", "8"))
    source = directory / _PREFIX / "oniguruma/src"
    helper_object = directory / "word_ids.o"
    c_flags = [
        "-fPIC",
        "-DHAVE_UNISTD_H=1",
        "-DHAVE_SYS_TYPES_H=1",
        "-DHAVE_SYS_TIME_H=1",
        "-DHAVE_ALLOCA_H=1",
        "-I",
        directory,
        "-I",
        source,
    ]
    c_objects = [directory / (name + ".o") for name in names]
    jobs = [["g++", "-std=c++17", "-O2", "-fPIC", "-I", source, "-c", assets / "word_ids.cpp", "-o", helper_object]]
    for name, output in zip(names, c_objects, strict=True):
        # regparse constructs the pattern once. Compile this large unit quickly and optimize the matching engine.
        optimization = "-O0" if name == "regparse.c" else "-O2"
        jobs.append(["gcc", optimization, *c_flags, "-c", source / name, "-o", output])
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(_compile, jobs))
    _compile(["gcc", "-shared", "-o", directory / "libonig.so", *c_objects])
    pending = directory / "pending.so"
    _compile(["g++", "-shared", "-o", pending, helper_object, "-L", directory, "-l:libonig.so", "-Wl,-rpath,$ORIGIN"])
    destination = directory / "libhalo_words.so"
    os.replace(pending, destination)
    return destination


def get_or_build(directory: Path, workers: int) -> Path | None:
    """Share one completed build among workers of this operation, with a normal HF fallback after any build failure."""
    if fcntl is None or workers < 1:
        return None
    destination = directory / "libhalo_words.so"
    unavailable = directory / "unavailable"
    try:
        with (directory / "build.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if unavailable.exists():
                return None
            if destination.is_file():
                return destination
            try:
                return _build(directory, workers)
            except (OSError, ValueError, MemoryError, RuntimeError, subprocess.SubprocessError, tarfile.TarError):
                unavailable.touch()
    except OSError:
        # The path may be unwritable or its filesystem may not support locks or publication.
        return None
    return None
