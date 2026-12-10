#!/bin/bash -l
#SBATCH --job-name=mistral-tok16
#SBATCH --partition=maint
#SBATCH --account=tech_team
#SBATCH --nodelist=dgx14
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=00:45:00

# Submit from the workspace root. dgx14 and dgx16 cache the same image.
# --compare-stock compares the private baseline. --compare-candidate COMMIT compares
# a committed implementation to upstream. --verify-candidate COMMIT runs the cold
# reproduction and CPU checks in a fresh checkout. --compare-trial COMMIT INCUMBENT
# measures a trial's additional gain over the incumbent, followed by focused tests.
set -eo pipefail
module load rootless-docker/1.75
set -u

row=mistral-small-4-tokenization-cpu16
mode=${1:-measure}
extra_check=${4:-}
case "$extra_check" in
    "") ;;
    --verify-byte-shards|--verify-matching-byte-shards|--verify-balanced-arrow|--verify-pool-payload|--verify-preparation-imports|--verify-parquet-reader)
        [[ "$mode" == --compare-trial ]] || { echo "Supplemental checks require --compare-trial." >&2; exit 2; } ;;
    *) echo "Unknown supplemental check: $extra_check" >&2; exit 2 ;;
esac
repeats=${HALO_COMPARE_REPEATS:-3}
if [[ ! "$repeats" =~ ^[1-9][0-9]*$ ]] || ((repeats < 3)); then
    echo "HALO_COMPARE_REPEATS must be a whole number of at least 3." >&2
    exit 2
fi
case "$mode" in
    measure|--compare-stock) ;;
    --compare-candidate|--verify-candidate|--test-candidate) : "${2:?A candidate commit is required}";;
    --compare-trial) : "${2:?A trial commit is required}" "${3:?An incumbent commit is required}";;
    *) echo "Unknown run mode: $mode" >&2; exit 2;;
esac
image=halo-local:blackwell-1.3.1-f46dfdbb0bd1
expected_image=sha256:88667eba8701a234a6bf2693159c26e687841e4d905132c2875c8c024739e6e9
output="$SLURM_SUBMIT_DIR/results/$row/$SLURM_JOB_ID"
mkdir -p "$output"
cp -- "${BASH_SOURCE[0]}" "$output/runner.sbatch"
sha256sum "$output/runner.sbatch" | cut -d' ' -f1 > "$output/runner.sha256"
docker info --format 'Docker {{.ServerVersion}}, {{json .SecurityOptions}}'
if ! docker image inspect "$expected_image" >/dev/null 2>&1; then
    zstd -qdc "$SLURM_SUBMIT_DIR/profiling/cache/${expected_image#sha256:}.tar.zst" | docker load
fi
if [[ $(docker image inspect --format '{{.Id}}' "$image" 2>/dev/null) != "$expected_image" ]]; then
    image=$expected_image
fi
[[ $(docker image inspect --format '{{.Id}}' "$image") == "$expected_image" ]]
docker image inspect --format 'Image {{.Id}}, source {{index .Config.Labels "org.opencontainers.image.revision"}}' "$image"
upstream=$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$image")
base=$upstream
cpu_list=$(srun -n1 -c16 python3 - <<'PY'
import os
from pathlib import Path

# Slurm's core cgroup includes both hardware threads of each allocated core.
cores = {}
for cpu in sorted(os.sched_getaffinity(0)):
    siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
    cores.setdefault(siblings, cpu)
assert len(cores) == 16, cores
print(",".join(map(str, cores.values())))
PY
)
echo "Job $SLURM_JOB_ID on $(hostname), Slurm CPU IDs: $cpu_list"
scratch=$(mktemp -d "/tmp/halo-tokenization-$SLURM_JOB_ID.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
source_root="$scratch"
strict_args=()
if [[ ${HALO_READONLY_REPLICATION:-0} == 1 ]]; then
    [[ "$mode" == --compare-candidate ]] || { echo "Read-only replication expects a stock paired comparison." >&2; exit 2; }
    # Keep the measured checkout out of the container's writable results and working directories.
    source_root=$(mktemp -d "/tmp/halo-readonly-source-$SLURM_JOB_ID.XXXXXX")
    trap 'rm -rf -- "$scratch" "$source_root"' EXIT
    strict_args=(--read-only --tmpfs /tmp:rw,exec,nosuid,nodev,size=8g --tmpfs /root:rw,nosuid,nodev,mode=0700,size=1g)
    if [[ $(docker info --format '{{.CPUSet}}') == true ]]; then
        strict_args+=(--cpuset-cpus "$cpu_list")
    fi
    printf '%s\n' "${strict_args[@]}" > "$output/container-options.txt"
fi
if [[ "$mode" == --compare-trial ]]; then
    mkdir "$scratch/diagnostics"
    cp "$SLURM_SUBMIT_DIR/slurm/tokenization-equivalence.py" "$scratch/diagnostics/"
    cp "$scratch/diagnostics/tokenization-equivalence.py" "$output/equivalence-probe.py.txt"
    case "$extra_check" in
        --verify-byte-shards|--verify-matching-byte-shards|--verify-balanced-arrow|--verify-preparation-imports|--verify-parquet-reader)
            cp "$SLURM_SUBMIT_DIR/slurm/byte-shard-equivalence.py" "$scratch/diagnostics/"
            cp "$scratch/diagnostics/byte-shard-equivalence.py" "$output/byte-shard-probe.py.txt" ;;
    esac
    if [[ "$extra_check" == --verify-balanced-arrow ]]; then
        cp "$SLURM_SUBMIT_DIR/slurm/arrow-writer-equivalence.py" "$scratch/diagnostics/"
        cp "$scratch/diagnostics/arrow-writer-equivalence.py" "$output/arrow-writer-probe.py.txt"
    fi
fi
if [[ "$mode" == --verify-candidate ]]; then
    mkdir "$scratch/diagnostics"
    for probe in preflight.py format_and_sampling.py custom_components.py mistral_cache.py; do
        cp "$SLURM_SUBMIT_DIR/profiling/tokenizer-general-correctness/$probe" "$scratch/diagnostics/"
    done
    (cd "$scratch/diagnostics" && sha256sum *.py) > "$output/general-preflight-sources.sha256"
    mkdir "$scratch/diagnostics/dataset-methods"
    for probe in verify.py methods.py formats.py cache_and_filter.py; do
        cp "$SLURM_SUBMIT_DIR/profiling/dataset-method-correctness/$probe" "$scratch/diagnostics/dataset-methods/"
    done
    (cd "$scratch/diagnostics/dataset-methods" && sha256sum *.py) > "$output/dataset-methods-sources.sha256"
fi
df -h "$scratch"
# The reference kit imports helpers from tests/, which the release image omits.
repo="$SLURM_SUBMIT_DIR/compete/halo-private"
mkdir "$source_root/checkout"
if [[ "$mode" == --compare-trial ]]; then
    base=$(git -C "$repo" rev-parse --verify "$3^{commit}")
fi
if [[ "$mode" != measure ]]; then
    head=$(git -C "$repo" rev-parse --verify "${2:-HEAD}^{commit}")
    # Independent candidates can be sibling commits. Both must descend from the pinned release.
    git -C "$repo" merge-base --is-ancestor "$upstream" "$base"
    git -C "$repo" merge-base --is-ancestor "$upstream" "$head"
    if [[ "$mode" == --compare-stock ]] && ! git -C "$repo" diff --quiet "$base" "$head" -- . ':(exclude)competition/**'; then
        echo "The stock comparison expects an unchanged implementation." >&2; exit 1;
    fi
    git -C "$source_root/checkout" init -q
    git -C "$source_root/checkout" fetch -q --no-tags --depth=1 "$repo" "$base" "$head"
    git -C "$source_root/checkout" checkout -q --detach "$head"
    if [[ ( "$mode" == --test-candidate || "$mode" == --verify-candidate || "$mode" == --compare-trial ) && -f "$source_root/checkout/tests/cpu/data/test_native_text_tokenization.py" ]]; then
        # The historical-cache test exercises the actual public processor stored in this Git blob.
        # A one-commit checkout can omit it. Materialize only that source fixture for the test suite.
        historical_blob=0df9baf88c2d4306e8be260950816a02679c694e
        git -C "$repo" cat-file blob "$historical_blob" |
            git -C "$source_root/checkout" hash-object -w --stdin > "$output/test-source-blob.txt"
        [[ $(<"$output/test-source-blob.txt") == "$historical_blob" ]]
    fi
    git -C "$source_root/checkout" rev-parse HEAD > "$output/head-commit.txt"
    printf '%s\n' "$base" > "$output/base-commit.txt"
else
    git -C "$repo" archive "$base" | tar -xf - -C "$source_root/checkout"
fi

# Store caches and timed outputs on local disk. Copy measurements and logs
# to the shared workspace after each run so later allocations can read them.
checkout_access=ro
if [[ "$mode" == --verify-candidate || "$mode" == --compare-trial || "$mode" == --test-candidate ]]; then checkout_access=rw; fi
docker run --rm -i --pull=never "${strict_args[@]}" --shm-size=4g --env NVIDIA_VISIBLE_DEVICES=void \
    --mount "type=bind,src=$scratch,dst=/scratch" \
    --volume "$source_root/checkout:/workspace:$checkout_access" \
    --mount "type=bind,src=$output,dst=/results" \
    --env HF_HOME=/scratch/hf --env REF_ROOT=/scratch/reference --env BASH_ENV=/dev/null \
    --workdir /workspace "$image" taskset -c "$cpu_list" bash -seu -- "$row" "$mode" "$base" "$repeats" <<'SH'
row=$1
kit=scripts/benchmarks/reference/compare.py
if [[ -f /results/container-options.txt ]]; then
    python - <<'MOUNTS'
import json
from pathlib import Path
expected = {"/": "ro", "/workspace": "ro", "/tmp": "rw", "/root": "rw", "/scratch": "rw", "/results": "rw"}
mounts = {}
for entry in Path("/proc/self/mountinfo").read_text().splitlines():
    parts = entry.split()
    if parts[4] in expected:
        mounts[parts[4]] = {"options": parts[5].split(","), "fs": entry.split(" - ", 1)[1].split()[0]}
assert set(mounts) == set(expected)
assert all(mode in mounts[path]["options"] for path, mode in expected.items())
assert mounts["/tmp"]["fs"] == "tmpfs" and not Path("/scratch/checkout").exists()
Path("/results/mounts.json").write_text(json.dumps(mounts, indent=2) + "\n")
MOUNTS
fi
test_native_text_tokenization() {
    local test_file=tests/cpu/data/test_native_text_tokenization.py
    if [[ -f "$test_file" ]]; then
        pytest -q -p no:cacheprovider -m cpu "$test_file" > /results/native-text-tokenization-tests.log 2>&1
    fi
}
test_tokenization() {
    pytest -q -p no:cacheprovider -m cpu \
        tests/cpu/data/test_rejection_sentinels.py tests/cpu/data/test_preprocess_terminator_resolution.py \
        tests/cpu/data/test_sft_raw_text_splits.py tests/cpu/data/test_preprocessing.py \
        tests/cpu/data/test_packed_span_policy.py tests/cpu/data/test_served_stops.py \
        tests/cpu/data/test_injected_block_spans.py tests/cpu/model_loading/test_gigatoken_backend.py \
        > /results/tokenization-tests.log 2>&1
    test_native_text_tokenization
}
if [[ "$2" == --test-candidate ]]; then
    ruff check --no-cache . > /results/ruff.log 2>&1
    test_tokenization
    exit
fi
if [[ "$2" == --verify-candidate ]]; then
    # Include the download and data preparation in the command's wall time.
    python - "$kit" "$row" <<'PY'
import subprocess
import sys
import time
from pathlib import Path

start = time.monotonic()
with Path("/results/candidate.log").open("w") as log:
    subprocess.run([sys.executable, sys.argv[1], "measure", sys.argv[2]], stdout=log, stderr=subprocess.STDOUT, check=True)
Path("/results/candidate-cold-seconds.txt").write_text(f"{time.monotonic()-start:.3f}\n")
PY
    cp "$REF_ROOT/measure/$row/sample/measure.json" /results/candidate-measure.json
    cp "$REF_ROOT/measure/$row/sample/recording.json" /results/candidate-recording.json
    cp "$REF_ROOT/measure/$row/sample/config.yaml" /results/candidate-config.yaml
    ruff check --no-cache . > /results/ruff.log 2>&1
    test_tokenization
    snapshot=$(python -c 'import json; from pathlib import Path; print(json.loads(Path("/results/candidate-recording.json").read_bytes())["tokenizer"])')
    python /scratch/diagnostics/preflight.py --checkout /workspace --tokenizer "$snapshot" \
        --output /results/general-preflight.json > /results/general-preflight.log 2>&1
    python /scratch/diagnostics/dataset-methods/verify.py --checkout /workspace \
        --output /results/dataset-methods.json > /results/dataset-methods.log 2>&1
    pytest -q -p no:cacheprovider -m cpu tests/cpu/conventions > /results/conventions.log 2>&1
    exit
fi
if [[ "$2" == --compare-stock || "$2" == --compare-candidate || "$2" == --compare-trial ]]; then
    mkdir /scratch/paired
    # Preserve small evidence files even if a verification fails.
    trap 'cd /scratch && find paired -type f \( -name "*.log" -o -name "*.json" -o -name "*.yaml" \) -size -10M -exec cp --parents -t /results {} +' EXIT
    status=0
    python "$kit" run "$row" --root "$REF_ROOT" --base "$3" --repeats "$4" --out /scratch/paired || status=$?
    [[ -f /scratch/paired/result.json ]] || exit 1
    python "$kit" report /scratch/paired > /results/report.txt
    cat /results/report.txt
    if [[ "$2" == --compare-trial ]]; then
        ruff check --no-cache . > /results/ruff.log 2>&1
        pytest -q -p no:cacheprovider -m cpu tests/cpu/data/test_rejection_sentinels.py \
            > /results/tokenization-tests.log 2>&1
        test_native_text_tokenization
    fi
    exit "$status"
fi
python "$kit" data "$row" --root "$REF_ROOT"
for trial in warmup run-1 run-2 run-3; do
    trial_dir="/scratch/$trial"
    echo "Starting $trial"
    if ! python "$kit" measure "$row" --root "$REF_ROOT" --out "$trial_dir" >"/results/$trial.log" 2>&1; then
        [[ ! -d "$trial_dir" ]] || cp -r "$trial_dir" "/results/$trial"
        tail -c 4000 "/results/$trial.log" >&2
        exit 1
    fi
    mkdir "/results/$trial"
    cp "$trial_dir/measure.json" "$trial_dir/recording.json" "$trial_dir/launch.log" "/results/$trial/"
    echo "Finished $trial"
done
SH

if [[ "$mode" == --compare-trial ]]; then
    mkdir "$scratch/incumbent"
    git -C "$source_root/checkout" archive "$base" | tar -xf - -C "$scratch/incumbent"
    docker run --rm -i --pull=never --network none --env NVIDIA_VISIBLE_DEVICES=void \
        --mount "type=bind,src=$scratch,dst=/scratch" \
        --mount "type=bind,src=$output,dst=/results" \
        --mount "type=bind,src=$scratch/diagnostics,dst=/diagnostics,readonly" \
        --env HF_HOME=/scratch/hf --env HF_HUB_OFFLINE=1 --env BASH_ENV=/dev/null \
        "$image" taskset -c "$cpu_list" bash -seu -- "$extra_check" <<'PROBE'
snapshot=/scratch/hf/hub/models--mistralai--Mistral-Small-4-119B-2603/snapshots/a11f36bebf709121056b1dbcc943d1c6afbe494d
case "$1" in
    --verify-byte-shards|--verify-matching-byte-shards|--verify-preparation-imports|--verify-parquet-reader) shard_probe=/diagnostics/byte-shard-equivalence.py ;;
    --verify-balanced-arrow) shard_probe=/diagnostics/arrow-writer-equivalence.py ;;
    *) shard_probe="" ;;
esac
for side in incumbent checkout; do
    cd "/scratch/$side"
    HF_DATASETS_CACHE="/scratch/equivalence-cache-$side" PYTHONPATH="$PWD" \
        python /diagnostics/tokenization-equivalence.py --tokenizer "$snapshot" \
        --output "/results/equivalence-$side.json" > "/results/equivalence-$side.log" 2>&1
    if [[ -n "$shard_probe" ]]; then
        HF_DATASETS_CACHE="/scratch/byte-shard-cache-$side" PYTHONPATH="$PWD" \
            python "$shard_probe" --tokenizer "$snapshot" \
            --output "/results/byte-shard-$side.json" > "/results/byte-shard-$side.log" 2>&1
    fi
done
cmp /results/equivalence-incumbent.json /results/equivalence-checkout.json
if [[ -n "$shard_probe" ]]; then
    python - "$1" <<'PY'
import json
import sys
from pathlib import Path
def load(side):
    return json.loads(Path(f"/results/byte-shard-{side}.json").read_text())
base, head = load("incumbent"), load("checkout")
assert base["semantics"] == head["semantics"], "Byte-shard fixtures produced different outputs"
if sys.argv[1] in {"--verify-matching-byte-shards", "--verify-balanced-arrow", "--verify-preparation-imports", "--verify-parquet-reader"}:
    assert base["partition"] == head["partition"], "Worker boundaries differed between batched and scalar processing"
    assert len({w["input_rows"] for w in head["partition"]}) > 1, "Expected unequal row counts on skewed text"
else:
    assert base["partition"] != head["partition"], "Fixture did not exercise the new partition"
if sys.argv[1] == "--verify-balanced-arrow":
    assert base["writer"]["return_type"] == "dict", base["writer"]
    assert head["writer"]["return_type"] == "pyarrow.Table" and head["writer"]["shared_offsets"], head["writer"]
PY
fi
if [[ "$1" == --verify-preparation-imports ]]; then
    cd /scratch/checkout
    PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 HF_DATASETS_CACHE=/scratch/preparation-tests-cache \
        pytest -q -p no:cacheprovider -m cpu tests/cpu/models/test_qwen4_moe_processor.py \
        tests/cpu/data/test_preprocess_terminator_resolution.py \
        tests/cpu/checkpoint/test_cli_trust_remote_code_policy.py::test_prepare_dataset_threads_the_flag_into_the_label_bake_config_read \
        > /results/preparation-import-tests.log 2>&1
fi
if [[ "$1" == --verify-parquet-reader ]]; then
    cd /scratch/checkout
    python - <<'FORMATS' > /results/parquet-runtime.json
import importlib.util
import json
from importlib.metadata import PackageNotFoundError, version
packages = ("pyarrow", "datasets", "thrift", "thriftpy2", "fastparquet")
observed = {}
for name in packages:
    try:
        observed[name] = version(name)
    except PackageNotFoundError:
        observed[name] = "module present" if importlib.util.find_spec(name) else None
print(json.dumps(observed, indent=2))
FORMATS
    source_tests=(tests/cpu/data/test_local_data_file_sources.py tests/cpu/data/test_loading_guards.py
                  tests/cpu/data/test_ambiguous_hub_source.py)
    if [[ -f tests/cpu/data/test_local_parquet_pages.py ]]; then
        source_tests+=(tests/cpu/data/test_local_parquet_pages.py tests/cpu/data/test_processing_threads.py
                       tests/cpu/test_hardware.py)
    fi
    if [[ -f tests/cpu/data/test_parquet_write_windows.py ]]; then
        source_tests+=(tests/cpu/data/test_parquet_write_windows.py)
    fi
    if [[ -f tests/cpu/data/test_parquet_direct_read.py ]]; then
        source_tests+=(tests/cpu/data/test_parquet_direct_read.py)
    fi
    PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 HF_DATASETS_CACHE=/scratch/parquet-tests-cache \
        pytest -q -p no:cacheprovider -m cpu "${source_tests[@]}" > /results/parquet-reader-tests.log 2>&1
fi
if [[ "$1" == --verify-pool-payload ]]; then
    cd /scratch/checkout
    PYTHONPATH="$PWD" HF_DATASETS_CACHE=/scratch/pool-test-cache \
        pytest -q -p no:cacheprovider -m cpu tests/cpu/data/test_map_callable_pickling.py \
        > /results/pool-payload-tests.log 2>&1
fi
PROBE
fi
