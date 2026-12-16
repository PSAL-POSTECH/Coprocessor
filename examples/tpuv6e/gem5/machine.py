# The VLIW TPU machine of the v6e and the v3 (examples/tpuv3/gem5/machine.py is a link to this file): the tpu
# machine (examples/tpu/gem5/machine.py) with a VLIW pool (vliw_pool of its vpu_config.py) and a MultiPortScratchpad.
# Usage: gem5.opt machine.py -c BINARY --model libtpuv6e.so --machine-config machine.yml
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "tpu_machine",
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "tpu", "gem5", "machine.py"))
tpu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tpu)

tpu.simulate(tpu.machine(tpu.arguments(), tpu.vliw_pool, tpu.multiport_scratchpad))
