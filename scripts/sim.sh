# shellcheck shell=bash
# Sourced by the run scripts: which simulators to use, and how each one is started.
# Reads the caller's positional arguments [build-dir [spike [pk [gem5.opt [qemu-riscv64]]]]].

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../setup/versions.env
source "$REPO/setup/versions.env"

BUILD="${1:-${BUILD:-$REPO/build}}"
SPIKE="${2:-${SPIKE:-$SPIKE_BIN}}"
PK="${3:-${PK:-$PK_BIN}}"
GEM5="${4:-${GEM5:-$GEM5_BIN}}"
QEMU="${5:-${QEMU:-$QEMU_BIN}}"

for needed in "$BUILD" "$SPIKE" "$PK" "$GEM5" "$QEMU"; do
  [ -e "$needed" ] && continue
  echo "$needed: not found -- run setup/setup.sh, or pass [build-dir [spike [pk [gem5.opt [qemu-riscv64]]]]]" >&2
  exit 2
done
BUILD="$(cd "$BUILD" && pwd)" || { echo "$BUILD: cannot resolve the build directory" >&2; exit 2; }

[ -d "$TOOLCHAIN_ROOT/bin" ] && PATH="$TOOLCHAIN_ROOT/bin:$PATH"

# rv_program <source.S> <elf> [link options]
rv_program() {
  rm -f "$2" "$2.o" || return
  clang --target=riscv64 -march=rv64gcv_xsfvcp -c "$1" -o "$2.o" || return
  riscv64-unknown-elf-gcc -static "${@:3}" "$2.o" -o "$2" || return
}

# machine_with <base.yml> ['key: value' ...]: the base description on standard output, each key given in place of the
# base's line for it
machine_with() {
  local base=$1 line drop=()
  shift
  for line; do drop+=(-e "^${line%%:*}:"); done
  if [ ${#drop[@]} -gt 0 ]; then grep -v "${drop[@]}" "$base"; else cat "$base"; fi
  [ $# -gt 0 ] && printf '%s\n' "$@"
  return 0
}

# machine_over <base.yml> <overlay.yml>: machine_with the base and each 'key: value' line of the overlay
machine_over() {
  local lines
  mapfile -t lines < <(grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' "$2")
  machine_with "$1" "${lines[@]}"
}

# flat_machine <machine.yml>: the path of the description with each one-level mapping written as `key.member` scalars,
# which Spike's own reader keeps (it reads top-level scalars only); a refused description ends there with the reason.
flat_machine() {
  local flat="$BUILD/spike-flat-$(printf %s "$1" | md5sum | cut -c1-12).yml"
  "$PYTHON" -c '
import sys
sys.path.insert(0, sys.argv[1])
from machine_description import machine_description
for key, value in machine_description(sys.argv[2]).items():
    print(key + ": \x27" + value.replace("\x27", "\x27\x27") + "\x27")
' "$REPO/examples" "$1" > "$flat" || return
  echo "$flat"
}

# spike_command <model.so> <machine.yml, or ""> [spike options]
# Sets SIM_COMMAND to the command that runs a program under Spike, the program (and its arguments) to follow.
# A machine description says the lanes, the scratchpad and VLEN; without one, VLEN is given here.
spike_command() {
  local machine=(--varch=vlen:256,elen:64) flat
  if [ -n "$2" ]; then
    flat=$(flat_machine "$2") || return
    machine=("--machine-config=$flat")
  fi
  SIM_COMMAND=("$SPIKE" --extlib="$1" --isa=rv64gcv_zfh_zfbfmin_zvfbfmin_zvfbfwma_xcoprocessor "${machine[@]}" "${@:3}" "$PK")
}

# spike_run <model.so> <machine.yml, or ""> <elf> [spike options]
spike_run() {
  spike_command "$1" "$2" "${@:4}" && "${SIM_COMMAND[@]}" "$3"
}

# qemu_command <model.so> <machine.yml> [--base-path=dir] [--trace=file]
# Sets SIM_COMMAND to the command that runs a program under QEMU linux-user (options come from the environment).
# Every machine value is the description's; the compute-kernel range is the ELF's. --trace logs the translated code to <file>.
qemu_command() {
  local option trace=()
  SIM_COMMAND=(env "PYTORCHSIM_EXTLIB=$1" "PYTORCHSIM_MACHINE_CONFIG=$2")
  for option in "${@:3}"; do
    case "$option" in
      --base-path=*) SIM_COMMAND+=("PYTORCHSIM_BASE_PATH=${option#*=}") ;;
      --trace=*) trace=(-d in_asm -D "${option#*=}") ;;
      *) echo "qemu_command: $option: not an option QEMU takes from the environment" >&2; return 2 ;;
    esac
  done
  SIM_COMMAND+=("$QEMU" "${trace[@]}")
}

# qemu_run <model.so> <machine.yml> <elf> [qemu_command options]
qemu_run() {
  qemu_command "$1" "$2" "${@:4}" && "${SIM_COMMAND[@]}" "$3"
}

# sim_command <spike|qemu> <model.so> <machine.yml> [--kernel-addr=lo:hi] [--base-path=dir]
# SIM_COMMAND for either: the options both take, in Spike's spelling. --kernel-addr is Spike's way to say the kernel
# range; QEMU reads it from the ELF, so it is not passed there.
sim_command() {
  local sim=$1 options=() option
  for option in "${@:4}"; do
    [ "$sim" = qemu ] && [[ $option == --kernel-addr=* ]] || options+=("$option")
  done
  "${sim}_command" "${@:2:2}" "${options[@]}"
}

# gem5_run <output-dir> <model.so> <machine.yml, or ""> <elf> [fixture options]
gem5_run() {
  local description=()
  [ -n "$3" ] && description=(--config "$3")
  "$GEM5" -d "$1" "$REPO/examples/gem5_se.py" --model "$2" "${description[@]}" "${@:5}" "$4"
}

# gem5_bare_run <output-dir> <model.so> <elf> [fixture options]
gem5_bare_run() {
  "$GEM5" -d "$1" "$REPO/tests/contract/gem5_bare.py" --model "$2" "${@:4}" "$3"
}

# gem5_config <m5out> <section> <key>: the key's value in the section of the run's config.ini
gem5_config() {
  awk -v section="[$2]" -v key="$3=" '/^\[/ { in_section = ($0 == section) }
    in_section && index($0, key) == 1 { print substr($0, length(key) + 1); exit }' "$1/config.ini"
}

# gem5_window <m5out> <dump> <name>: the value of the stat named <name> in the dump-th dump, 0 if the dump does not print it
gem5_window() {
  awk -v want="$3" -v n="$2" '/Begin Simulation Statistics/ { s++ } s == n && $1 == want { v = $2 } END { print v + 0 }' \
    "$1/stats.txt"
}

# spike_illegal <log> [insn as 8 hex digits]
spike_illegal() {
  local insn=${2:-'[0-9a-f]{8}'}
  grep -Fxq 'An illegal instruction was executed!' "$1" &&
    grep -Eq "^pc [0-9a-f]+ va/inst 0*$insn sr [0-9a-f]+\$" "$1"
}

# gem5_illegal <log> [insn as 8 hex digits]
gem5_illegal() {
  local insn=${2:-'[0-9a-f]{8}'}
  grep -Eq "panic: Illegal instruction 0x[0-9a-f]*$insn at pc .*: no Coprocessor model owns it\$" "$1"
}

# qemu_illegal <log> [insn as 8 hex digits]: the program died of SIGILL, as QEMU says it, and the last instruction QEMU
# translated is the one (<log>.in_asm, from qemu_run's --trace=<log>.in_asm)
qemu_illegal() {
  local insn=${2:-'[0-9a-f]{8}'}
  grep -Fq 'Illegal instruction' "$1" &&
    grep -E '^0x[0-9a-f]+: ' "$1.in_asm" | tail -n 1 | grep -Eq "^0x[0-9a-f]+: +0*$insn "
}
