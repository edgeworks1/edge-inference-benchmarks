# Entry points of the STM32N6 (NUCLEO-N657X0-Q) measurement.
# Runs on the host (WSL). The ST tools are Windows programs, called through WSL interop by
# scripts/dk.sh inside a Windows work folder; nothing here runs in Docker (README.md explains why).
#
#   make setup      create or update the work folder, venv and config.json (generate runs it too)
#   make generate   compile model/model.{tflite,onnx} (stedgeai generate), no board needed
#   make load       generate + build the ST validation app with it and start it on the board
#   make measure    load + profile on the board, record results -> ml/outputs/<checkpoint>/results.json
#   make layers     load + time per layer (CPU) or epoch (NPU) -> build/layers/<device name>/
#
# Parameters (Windows paths with forward slashes):
#   STEDGEAI_DIR  ST Edge AI Core installation
#   CUBEIDE_DIR   folder containing stm32cubeide.exe (make, Arm GCC and ST-LINK tools come from it)
#   N6_WORK_DIR   work folder on a local Windows drive: venv, config.json, compiled model
#   CUBEPROG_CLI  standalone STM32_Programmer_CLI.exe (required, see toolchain.mk)
# Tool versions: toolchain.mk (setup fails on any other installed version)
# Variants (variants.md):
#   CORE   npu (default): Neural-ART NPU; cpu: Cortex-M55 only (ST's CM55_Validation app)
#   EC     1: NPU epoch controller on (default 0)
#   WEIGHTS flash (default): weights in the external flash; ram: in internal RAM (NPU only)
#   CLOCK  one clock changed for this build: cpu=<MHz>, flash=<MHz> or npu=<MHz>
#
# Usage from the repo root: make -C firmware/stm32n6 <target>

STEDGEAI_DIR ?= C:/ST/STEdgeAI/4.0
CUBEIDE_DIR  ?= C:/ST/STM32CubeIDE_1.18.1/STM32CubeIDE
N6_WORK_DIR  ?= C:/work/n6
CUBEPROG_CLI ?= C:/Program Files/STMicroelectronics/STM32Cube/STM32CubeProgrammer/bin/STM32_Programmer_CLI.exe
export STEDGEAI_DIR CUBEIDE_DIR N6_WORK_DIR CUBEPROG_CLI

CORE    ?= npu
EC      ?= 0
WEIGHTS ?= flash
CLOCK   ?=
export CORE EC WEIGHTS CLOCK
ifeq ($(CORE)$(EC),cpu1)
$(error EC=1 needs the NPU, not CORE=cpu)
endif
ifeq ($(CORE)$(WEIGHTS),cpuram)
$(error WEIGHTS=ram needs the NPU, not CORE=cpu)
endif

# Folder of this Makefile -> works from any current directory
HERE     := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
COMPOSE  := docker compose -f $(HERE)../../compose.yaml
DK       := $(HERE)scripts/dk.sh
RUN_JSON := $(HERE)build/run.json

# After HERE: include appends to MAKEFILE_LIST
include $(HERE)toolchain.mk
export STEDGEAI_VERSION CUBEIDE_VERSION CUBEPROG_VERSION

# make -C ml to-stm32n6 leaves one model file here. Device name = format + variant suffixes
# (stm32n6, stm32n6-onnx-cpu, ...), so measurements never overwrite each other.
MODEL  := $(or $(wildcard $(HERE)model/model.*),$(HERE)model/model.tflite)
TARGET := stm32n6$(if $(filter %.onnx,$(MODEL)),-onnx)$(if $(filter cpu,$(CORE)),-cpu)$(if $(filter 1,$(EC)),-ec)$(if $(filter ram,$(WEIGHTS)),-ram)$(if $(CLOCK),-$(subst =,,$(CLOCK)))
export TARGET

.PHONY: setup generate load measure layers

setup:
	$(DK) setup

generate:
	$(DK) generate $(MODEL)

load: generate
	$(DK) load

# run.json goes to the ml container on stdin, which links it to its model via the sha256
measure: load
	$(DK) measure $(MODEL) $(RUN_JSON)
	$(COMPOSE) run --rm -T ml results record < $(RUN_JSON)

layers: load
	$(DK) layers $(HERE)build/layers/$(TARGET)
