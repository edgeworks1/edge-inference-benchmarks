#!/usr/bin/env bash
# Host-side helpers for the STM32N6 (NUCLEO-N657X0-Q). The ST tools are Windows programs: they run
# through WSL interop inside the Windows work folder $N6_WORK_DIR. Called by the Makefile.
#
#   dk.sh setup              create or update the work folder, venv and config.json
#   dk.sh generate <model>   setup, then copy a .tflite/.onnx into the work folder and compile it
#   dk.sh load               build the ST validation app with the compiled model and start it
#   dk.sh measure <model> <run.json>   profile the loaded model and write run.json
#
# Configuration (Windows paths with forward slashes, exported by the Makefile):
# STEDGEAI_DIR, CUBEIDE_DIR, N6_WORK_DIR and CUBEPROG_CLI; the tested tool versions
# STEDGEAI_VERSION, CUBEIDE_VERSION and CUBEPROG_VERSION from toolchain.mk.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(wslpath -u "$N6_WORK_DIR")
STEDGEAI=$(wslpath -u "$STEDGEAI_DIR")/Utilities/windows/stedgeai.exe
readonly HERE WORK STEDGEAI
readonly PYTHON=.venv/Scripts/python.exe
# ST's test application; the loader copies network.c into it and builds it in place
readonly VALIDATION_APP=Projects/STM32N6570-DK/Applications/NPU_Validation

usage() {
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
}

fail() {
    echo "dk.sh: $*" >&2
    exit 1
}

# Windows programs need a current directory on a Windows drive and never get a WSL path:
# cmd cannot enter \\wsl.localhost\..., and make inside the ST scripts fails on it.
in_work_dir() {
    (cd "$WORK" && "$@")
}

# Our helper scripts run with the venv's Windows Python, so they are copied next to it.
copy_scripts() {
    mkdir -p "$WORK/scripts"
    cp "$HERE"/scripts/*.py "$WORK/scripts/"
}

# Read by n6_loader.py: forward slashes only and no BOM. The loader takes GCC, make and the GDB
# server from CubeIDE, the CubeProgrammer from CUBEPROG_CLI (toolchain.mk says why).
write_loader_config() {
    cat > "$WORK/config.json" << EOF
{
  "compiler_type": "gcc",
  "cubeide_path": "$CUBEIDE_DIR",
  "cubeProgrammerCLI_binary_path": "$CUBEPROG_CLI"
}
EOF
    cat "$WORK/config.json"
}

# Installed versions: ST's components.xml one level above STEDGEAI_DIR, CubeIDE's .eclipseproduct,
# CubeProgrammer's bin/version
check_versions() {
    local components stedgeai cubeide cubeprog
    components=$(dirname "$(wslpath -u "$STEDGEAI_DIR")")/components.xml
    [[ -f $components ]] || fail "no $components (ST Edge AI Core not installed with ST's installer?)"
    stedgeai=$(sed -n '/<Name>stedgeai[0-9]*<\/Name>/,/<Version>/s:.*<Version>\(.*\)</Version>.*:\1:p' \
        "$components" | head -n 1)
    cubeide=$(sed -n 's/^version=//p' "$(wslpath -u "$CUBEIDE_DIR")/.eclipseproduct" | tr -d '\r')
    cubeprog=$(tr -d '\r\n' < "$(dirname "$(wslpath -u "$CUBEPROG_CLI")")/version")
    [[ $stedgeai == "$STEDGEAI_VERSION" ]] ||
        fail "ST Edge AI Core ${stedgeai:-?} installed, tested is $STEDGEAI_VERSION (toolchain.mk)"
    [[ $cubeide == "$CUBEIDE_VERSION" ]] ||
        fail "STM32CubeIDE ${cubeide:-?} installed, tested is $CUBEIDE_VERSION (toolchain.mk)"
    [[ $cubeprog == "$CUBEPROG_VERSION" ]] ||
        fail "STM32CubeProgrammer ${cubeprog:-?} installed, tested is $CUBEPROG_VERSION (toolchain.mk)"
}

# Idempotent and fast (~1.5 s once installed), so generate runs it every time: the venv always
# matches requirements.txt in the repo, also after a git pull.
setup() {
    [[ -f $STEDGEAI ]] || fail "stedgeai not found: $STEDGEAI (set STEDGEAI_DIR)"
    [[ -d $(wslpath -u "$CUBEIDE_DIR")/plugins ]] || fail "no STM32CubeIDE in $CUBEIDE_DIR (set CUBEIDE_DIR)"
    [[ -f $(wslpath -u "$CUBEPROG_CLI") ]] || fail "no STM32CubeProgrammer at $CUBEPROG_CLI (set CUBEPROG_CLI)"
    command -v uv.exe > /dev/null || fail "uv.exe not found (install uv on Windows)"
    check_versions

    mkdir -p "$WORK"
    cp "$HERE/requirements.txt" "$WORK/"
    in_work_dir uv.exe venv --allow-existing --python 3.11 .venv
    in_work_dir uv.exe pip install --python "$PYTHON" -r requirements.txt
    write_loader_config
    copy_scripts
}

# A fresh output folder per model, so a failed compile can never leave the previous model behind.
generate() {
    local model=$1 name
    [[ -f $model ]] || fail "model not found: $model (run make -C ml to-stm32n6 first)"
    name=$(basename "$model")

    setup
    cp "$model" "$WORK/$name"
    rm -rf "$WORK/st_ai_output"
    # No stdin: without a terminal (CI, IDE task, piped make) stedgeai otherwise hangs forever
    in_work_dir "$STEDGEAI" generate -m "$name" --target stm32n6 --st-neural-art -o st_ai_output \
        < /dev/null
    in_work_dir "$PYTHON" scripts/run_json.py check st_ai_output/network_c_info.json
}

# Flashes the weights into the external flash, then loads the app into RAM through the debugger.
# The loader does not report failure in its exit code, only in its last line.
start_app() {
    in_work_dir "$PYTHON" "$STEDGEAI_DIR/scripts/N6_scripts/n6_loader.py" --config config.json \
        --build-config N6-Nucleo --network-file "$N6_WORK_DIR/st_ai_output/network.c" \
        --project-path "$STEDGEAI_DIR/$VALIDATION_APP" 2>&1 | tee "$WORK/loader.log"
    grep -q "Start operation achieved successfully" "$WORK/loader.log"
}

# The debugger connection sometimes times out once ("Connection timed out"); a second try works.
load() {
    [[ -f $WORK/st_ai_output/network.c ]] || fail "no compiled model in $N6_WORK_DIR (run make generate first)"
    start_app || start_app ||
        fail "loading failed, see $N6_WORK_DIR/loader.log (board powered, ST tools closed?)"
}

# <model> names the file that was compiled; its work folder copy is what gets hashed.
# TARGET (exported by the Makefile) is the device name in results.json.
measure() {
    local name run_json=$2
    name=$(basename "$1")
    copy_scripts
    in_work_dir "$PYTHON" scripts/run_json.py measure "$name" st_ai_output/network_c_info.json \
        run.json --target "${TARGET:-stm32n6}" --cubeide "$CUBEIDE_VERSION" \
        --ai-runner "$STEDGEAI_DIR/scripts/ai_runner"
    mkdir -p "$(dirname "$run_json")"
    cp "$WORK/run.json" "$run_json"
}

case "${1:-}" in
    setup) (($# == 1)) || usage; setup ;;
    generate) (($# == 2)) || usage; generate "$2" ;;
    load) (($# == 1)) || usage; load ;;
    measure) (($# == 3)) || usage; measure "$2" "$3" ;;
    *) usage ;;
esac
