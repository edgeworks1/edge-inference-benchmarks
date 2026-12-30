#!/usr/bin/env bash
# Host-side helpers for the STM32N6 (NUCLEO-N657X0-Q). The ST tools are Windows programs: they run
# through WSL interop inside the Windows work folder $N6_WORK_DIR. Called by the Makefile.
#
#   dk.sh setup              create or update the work folder, venv and config.json
#   dk.sh generate <model>   setup, then copy a .tflite/.onnx into the work folder and compile it
#   dk.sh load               build the ST validation app with the compiled model and start it
#   dk.sh measure <model> <run.json>   profile the loaded model and write run.json
#   dk.sh layers <dir>       time per layer (CPU) or epoch (NPU) of the loaded model -> <dir>
#
# Configuration (Windows paths with forward slashes, exported by the Makefile):
# STEDGEAI_DIR, CUBEIDE_DIR, N6_WORK_DIR and CUBEPROG_CLI; the tested tool versions
# STEDGEAI_VERSION, CUBEIDE_VERSION and CUBEPROG_VERSION from toolchain.mk.
# Variants: CORE=npu|cpu (Neural-ART NPU or Cortex-M55 only), EC=0|1 (NPU epoch controller),
# WEIGHTS=flash|ram (NPU weights in the external flash or in internal RAM), CLOCK=cpu|flash|npu=<MHz>.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(wslpath -u "$N6_WORK_DIR")
STEDGEAI=$(wslpath -u "$STEDGEAI_DIR")/Utilities/windows/stedgeai.exe
CORE=${CORE:-npu} EC=${EC:-0} WEIGHTS=${WEIGHTS:-flash} CLOCK=${CLOCK:-}
readonly HERE WORK STEDGEAI CORE EC WEIGHTS CLOCK
readonly PYTHON=.venv/Scripts/python.exe
# ST's test applications; the loader copies network.c into one and builds it in place
readonly APPS=Projects/STM32N6570-DK/Applications
# Written by generate next to the compiled model: the core it was compiled for
readonly CORE_FILE=st_ai_output/core
# ST's original clock configuration (the same in both apps), saved before the first CLOCK patch
readonly CLOCK_ORIGINAL=$WORK/system_clock_config.c

usage() {
    sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//'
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

# Fails unless an installed version is the tested one from toolchain.mk
check_version() {
    local tool=$1 installed=$2 tested=$3
    [[ $installed == "$tested" ]] || fail "$tool ${installed:-?} installed, tested is $tested (toolchain.mk)"
}

# Compares the installed ST tools with toolchain.mk
check_versions() {
    local components stedgeai cubeide cubeprog

    # Installed versions: ST's components.xml one level above STEDGEAI_DIR (package "stedgeai…"),
    # CubeIDE's .eclipseproduct, CubeProgrammer's bin/version
    components=$(dirname "$(wslpath -u "$STEDGEAI_DIR")")/components.xml
    [[ -f $components ]] || fail "no $components (ST Edge AI Core not installed with ST's installer?)"
    stedgeai=$(grep -m 1 -A 10 '<Name>stedgeai' "$components" | grep -m 1 -oP '<Version>\K[^<]+')
    cubeide=$(sed -n 's/^version=//p' "$(wslpath -u "$CUBEIDE_DIR")/.eclipseproduct" | tr -d '\r')
    cubeprog=$(tr -d '\r\n' < "$(dirname "$(wslpath -u "$CUBEPROG_CLI")")/version")

    check_version "ST Edge AI Core" "$stedgeai" "$STEDGEAI_VERSION"
    check_version "STM32CubeIDE" "$cubeide" "$CUBEIDE_VERSION"
    check_version "STM32CubeProgrammer" "$cubeprog" "$CUBEPROG_VERSION"
}

# ST's "default" profile (its neural_art.json) plus the epoch controller (ec) and/or ST's memory
# map without external memories (ram)
write_neural_art_profile() {
    local options="--native-float --cache-maintenance --Ocache-opt --enable-virtual-mem-pools --Os --Oauto-sched"
    local pool="$STEDGEAI_DIR/Utilities/windows/targets/stm32/resources/NPU/STM32N6xx/stm32n6.mpool"
    local ram_pool="$STEDGEAI_DIR/scripts/N6_scripts/my_mpools/stm32n6__noextmem.mpool"
    cat > "$WORK/neural_art.json" << EOF
{"Profiles": {
  "ec": {"memory_pool": "$pool", "options": "$options --enable-epoch-controller"},
  "ram": {"memory_pool": "$ram_pool", "options": "$options"},
  "ram_ec": {"memory_pool": "$ram_pool", "options": "$options --enable-epoch-controller"}}}
EOF
}

# Idempotent and fast (~1.5 s once installed), so generate runs it every time: the venv always
# matches requirements.txt in the repo, also after a git pull.
setup() {
    # The tools must be installed where the Makefile says, in the tested versions
    [[ -f $STEDGEAI ]] || fail "stedgeai not found: $STEDGEAI (set STEDGEAI_DIR)"
    [[ -d $(wslpath -u "$CUBEIDE_DIR")/plugins ]] || fail "no STM32CubeIDE in $CUBEIDE_DIR (set CUBEIDE_DIR)"
    [[ -f $(wslpath -u "$CUBEPROG_CLI") ]] || fail "no STM32CubeProgrammer at $CUBEPROG_CLI (set CUBEPROG_CLI)"
    command -v uv.exe > /dev/null || fail "uv.exe not found (install uv on Windows)"
    check_versions

    # Work folder: venv, config files for ST's scripts, our helper scripts
    mkdir -p "$WORK"
    cp "$HERE/requirements.txt" "$HERE/config/cm55_mempool_nucleo.json" "$WORK/"
    in_work_dir uv.exe venv --allow-existing --python 3.11 .venv
    in_work_dir uv.exe pip install --python "$PYTHON" -r requirements.txt
    write_loader_config
    write_neural_art_profile
    copy_scripts
}

# stedgeai options per core (why: variants.md)
compile_args() {
    local profile=""
    [[ $WEIGHTS == ram ]] && profile=ram
    [[ $EC == 1 ]] && profile=${profile:+${profile}_}ec
    case $CORE in
        npu) echo "--st-neural-art${profile:+ $profile@neural_art.json}" ;;
        cpu) echo "--c-api legacy --binary --address 0x71000000 --memory-pool cm55_mempool_nucleo.json" ;;
        *) fail "unknown CORE=$CORE (npu or cpu)" ;;
    esac
}

# Compiles a .tflite/.onnx for CORE (EC, WEIGHTS) into st_ai_output/ in the work folder
generate() {
    local model=$1 name args
    [[ -f $model ]] || fail "model not found: $model (run make -C ml to-stm32n6 first)"
    name=$(basename "$model")
    args=$(compile_args)

    # Fresh output folder, so a failed compile never leaves the previous model behind. No stdin:
    # without a terminal (CI, IDE task, piped make) stedgeai otherwise hangs forever.
    setup
    cp "$model" "$WORK/$name"
    rm -rf "$WORK/st_ai_output"
    # shellcheck disable=SC2086 # args is a list of options
    in_work_dir "$STEDGEAI" generate -m "$name" --target stm32n6 $args -o st_ai_output < /dev/null

    # Stop if it does not fit the Nucleo; note the core for load
    in_work_dir "$PYTHON" scripts/run_json.py check st_ai_output/network_c_info.json
    echo "$CORE" > "$WORK/$CORE_FILE"
}

# Flashes the weights into the external flash, then loads the app into RAM through the debugger.
# ST has one app + loader per core. The loaders report failure only in their last line.
start_app() {
    local app=$1 loader=n6_loader.py
    [[ $app == CM55_Validation ]] && loader=cm55_loader.py
    in_work_dir "$PYTHON" "$STEDGEAI_DIR/scripts/N6_scripts/$loader" --config config.json \
        --build-config N6-Nucleo --network-file "$N6_WORK_DIR/st_ai_output/network.c" \
        --project-path "$STEDGEAI_DIR/$APPS/$app" 2>&1 | tee "$WORK/loader.log"
    grep -q "Start operation achieved successfully" "$WORK/loader.log"
}

# Puts ST's original clock configuration back (nothing to do before the first CLOCK build)
restore_clock_file() {
    if [[ -f $CLOCK_ORIGINAL ]]; then cp "$CLOCK_ORIGINAL" "$1"; fi
}

# Builds the ST app for CORE with the compiled model and starts it on the board
load() {
    local app=NPU_Validation clock_file compiled_core status=0
    [[ $CORE == cpu ]] && app=CM55_Validation
    clock_file=$(wslpath -u "$STEDGEAI_DIR")/$APPS/$app/Core/Src/system_clock_config.c

    # The compiled model must exist and match CORE
    [[ -f $WORK/$CORE_FILE ]] || fail "no compiled model in $N6_WORK_DIR (run make generate first)"
    compiled_core=$(cat "$WORK/$CORE_FILE")
    [[ $compiled_core == "$CORE" ]] ||
        fail "model was compiled for CORE=$compiled_core, not $CORE (run make generate)"

    # CLOCK: patch ST's clock file from the saved original (restoring it first undoes a crashed run)
    restore_clock_file "$clock_file"
    if [[ -n $CLOCK ]]; then
        [[ -f $CLOCK_ORIGINAL ]] || cp "$clock_file" "$CLOCK_ORIGINAL"
        python3 "$HERE/scripts/clock_patch.py" "$CLOCK_ORIGINAL" "$CLOCK" > "$WORK/clock_patched.c"
        cp "$WORK/clock_patched.c" "$clock_file"
    fi

    # Build and start, retry once (the debugger sometimes times out); then put the original back
    start_app "$app" || start_app "$app" || status=1
    restore_clock_file "$clock_file"
    ((status == 0)) || fail "loading failed, see $N6_WORK_DIR/loader.log (board powered, ST tools closed?)"
}

# <model> names the file that was compiled; its work folder copy is what gets hashed.
# TARGET (exported by the Makefile) is the device name in results.json.
measure() {
    local name run_json=$2
    name=$(basename "$1")
    copy_scripts
    in_work_dir "$PYTHON" scripts/run_json.py measure "$name" st_ai_output/network_c_info.json \
        run.json --target "${TARGET:-stm32n6}" --cubeide "$CUBEIDE_VERSION" --weights "$WEIGHTS" \
        --ai-runner "$STEDGEAI_DIR/scripts/ai_runner"
    mkdir -p "$(dirname "$run_json")"
    cp "$WORK/run.json" "$run_json"
}

# The compiler's description of the layers/epochs goes along, to name them
layers() {
    local dir=$1
    copy_scripts
    in_work_dir "$PYTHON" scripts/run_json.py layers layers.json --ai-runner "$STEDGEAI_DIR/scripts/ai_runner"
    mkdir -p "$dir"
    cp "$WORK/layers.json" "$WORK/st_ai_output/network_c_info.json" \
        "$WORK/st_ai_output/network_generate_report.txt" "$dir/"
}

case "${1:-}" in
    setup) (($# == 1)) || usage; setup ;;
    generate) (($# == 2)) || usage; generate "$2" ;;
    load) (($# == 1)) || usage; load ;;
    measure) (($# == 3)) || usage; measure "$2" "$3" ;;
    layers) (($# == 2)) || usage; layers "$2" ;;
    *) usage ;;
esac
