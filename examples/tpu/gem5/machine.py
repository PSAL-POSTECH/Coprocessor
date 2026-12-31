# The tpu machine in syscall emulation: PyTorchSim's gem5_script/script_systolic.py on the gem5 of branch vcix.
# Usage: gem5.opt machine.py -c BINARY --model libtpu.so --machine-config machine.yml
# examples/<model>/gem5/machine.py builds a model's machine with this file's functions, its own pool and scratchpad.
import os
import time
import argparse
import sys
import math
import m5
from m5.objects import *

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from machine_description import agreed, has_extension, machine_description, refuse
from vpu_config import split_pool, vliw_pool, vpu

def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--cmd", default="", help="The binary to run in syscall emulation mode.")
    parser.add_argument("-o", "--options", default="", help="""The options to pass to the binary, use around the entire string""")
    parser.add_argument("--cpu", choices=["RiscvAtomicSimpleCPU", "RiscvTimingSimpleCPU", "RiscvMinorCPU", "RiscvDerivO3CPU",
                                          "RiscvMinorCPU", "RiscvCustomCPU", "RiscvMinorV2CPU", "RiscvMinorV4CPU", "RiscvVPU",
                                          "RiscvSparseVPU"], default="RiscvVPU")
    parser.add_argument("--model", required=True, help="The accelerator model (.so) of the tpu unit.")
    parser.add_argument("--machine-config", required=True,
                        help="The machine description (YAML): the model's keys and every value of the machine.")
    return parser.parse_args()

class MultiBankMemorySystem():
    def __init__(self, bus_port, mem_range, num_banks, granule_size, total_bandwidth, latency):
        self.num_banks = num_banks
        self.latency = latency
        self.granule_size = granule_size

        self.intlvBits = int(math.log2(self.num_banks))
        self.intlvLowBit = int(math.log2(self.granule_size))
        self.intlvHighBit = self.intlvLowBit + self.intlvBits - 1
        self.mem_ctrls = []
        self.bandwidth_per_bank = self.divide_bandwidth(total_bandwidth[:-2], self.num_banks)

        self.create_memory_banks(bus_port, mem_range)

    # One memory per bank, interleaved over the range.
    def create_memory_banks(self, bus_port, mem_range):
        for i in range(self.num_banks):
            mem = SimpleMemory(latency=self.latency, bandwidth=self.bandwidth_per_bank)
            if self.num_banks!=1:
                print("intlvBits:",self.intlvBits, " intlvHighBits: ", self.intlvHighBit)
                mem.range = AddrRange(
                    start=mem_range.start, size=mem_range.size(),
                    intlvBits=self.intlvBits, intlvMatch=i, intlvHighBit=self.intlvHighBit
                )
            else:
                mem.range = AddrRange(start=mem_range.start, size=mem_range.size())
            mem.port = bus_port
            self.mem_ctrls.append(mem)

    def divide_bandwidth(self, total_bandwidth, num_banks):
        total_bandwidth_bytes = self.bandwidth_to_bytes(total_bandwidth)
        per_bank_bandwidth_bytes = total_bandwidth_bytes / num_banks
        return self.bytes_to_bandwidth(per_bank_bandwidth_bytes)

    def bandwidth_to_bytes(self, bandwidth):
        value, unit = bandwidth[:-2], bandwidth[-2:]
        value = float(value)
        if unit == "GB":
            return value * 1e9
        elif unit == "MB":
            return value * 1e6
        elif unit == "KB":
            return value * 1e3
        elif unit == "B":
            return value
        else:
            raise ValueError(f"Unknown bandwidth unit: {unit}")

    def bytes_to_bandwidth(self, bandwidth_bytes):
        if bandwidth_bytes >= 1e9:
            return f"{bandwidth_bytes / 1e9}GB/s"
        elif bandwidth_bytes >= 1e6:
            return f"{bandwidth_bytes / 1e6}MB/s"
        elif bandwidth_bytes >= 1e3:
            return f"{bandwidth_bytes / 1e3}KB/s"
        else:
            return f"{bandwidth_bytes}B/s"

    def get_ctrls(self):
        return self.mem_ctrls

# The instructions, by the model's names, that take VALU slots besides their unit's, under the key that says how many
# for each register.
VALU_SLOTS = {"tpu_misc_valu_slots": ["pack", "pack_interleaved", "unpack_lo", "unpack_hi", "unpack_b11", "minimum",
                                      "maximum"],
              "tpu_sfu_push_valu_slots": ["sfu_push"]}

def values(settings, path):
    def value(key, what):
        if key not in settings:
            refuse(path, f"{key} is required: {what}")
        return agreed(settings, path, key, None, None)
    return value

# machine <args> <pool> <scratchpad>: the system, its CPU the --cpu named; scratchpad(system, value) connects the CPU's
# data port and the bus's memory side.
def machine(args, pool, scratchpad):
    settings = machine_description(args.machine_config)
    value = values(settings, args.machine_config)
    valid_cpu = {
        "RiscvMinorCPU": lambda: RiscvMinorCPU(vsetStallCycles=value("vpu_vset_stall_cycles", "the stall after a vset")),
        "RiscvDerivO3CPU": RiscvO3CPU,
        "RiscvVPU": lambda: vpu(value, pool),
    }

    value("vpu_num_lanes", "the lanes of the vector unit")
    vlen = value("vpu_vector_length_bits", "the CPU's VLEN")
    binary = args.cmd

    # Main System Setup
    system = System()
    system.workload = SEWorkload.init_compatible(binary)

    # Clock setting
    system.clk_domain = SrcClockDomain()
    system.clk_domain.clock = f"{value('core_freq_mhz', 'the clock of the system and the CPU')}MHz"
    system.clk_domain.voltage_domain = VoltageDomain()

    fast_clk = SrcClockDomain()
    fast_clk.clock = f"{value('vpu_bus_clock_mhz', 'the clock of the memory bus')}MHz"
    fast_clk.voltage_domain = VoltageDomain()

    system.mem_mode = "timing"
    system.cache_line_size = value("vpu_cache_line_bytes", "cache_line_size of the system")
    system.cpu = valid_cpu[args.cpu]()
    system.cpu.ArchISA.vlen = vlen
    system.cpu.ArchISA.enable_Xwideregfile = has_extension(settings, "xwideregfile")
    for unit in system.cpu.executeFuncUnits.funcUnits:
        if isinstance(unit, MinorCoprocessorFU):
            unit.coprocessorModel = args.model
            unit.coprocessorConfigKeys = list(settings.keys())
            unit.coprocessorConfigValues = list(settings.values())
            slots = {insn: value(key, f"the VALU slots {insn} takes for each register")
                     for key, insns in VALU_SLOTS.items() for insn in insns}
            unit.coprocessorSlotInsns = list(slots.keys())
            unit.coprocessorSlotsPerRegister = list(slots.values())

    system.mem_ranges = [AddrRange(start=0, size=f"{value('vpu_memory_size_gb', 'size of the physical memory')}GiB")]

    system.membus = SpmXBar(
        width=value("vpu_bus_width_bytes", "width of the memory bus"),
        header_latency=value("vpu_bus_header_latency_cycles", "header_latency of the memory bus"),
        frontend_latency=value("vpu_bus_frontend_latency_cycles", "frontend_latency of the memory bus"),
        forward_latency=value("vpu_bus_forward_latency_cycles", "forward_latency of the memory bus"),
        response_latency=value("vpu_bus_response_latency_cycles", "response_latency of the memory bus"))
    system.membus.clk_domain = fast_clk

    # Instruction cache connection
    system.cpu.icache = NoncoherentCache(
        size=f"{value('vpu_icache_size_kb', 'size of the instruction cache')}KiB",
        assoc=value("vpu_icache_ways", "assoc of the instruction cache"),
        tag_latency=value("vpu_icache_tag_latency_cycles", "tag_latency of the instruction cache"),
        data_latency=value("vpu_icache_data_latency_cycles", "data_latency of the instruction cache"),
        response_latency=value("vpu_icache_response_latency_cycles", "response_latency of the instruction cache"),
        mshrs=value("vpu_icache_mshr_entries", "mshrs of the instruction cache"),
        tgts_per_mshr=value("vpu_icache_targets_per_mshr", "tgts_per_mshr of the instruction cache"))
    system.cpu.icache.cpu_side = system.cpu.icache_port
    system.cpu.icache.mem_side = system.membus.cpu_side_ports
    scratchpad(system, value)
    system.cpu.createInterruptController()

    system.system_port = system.membus.cpu_side_ports

    process = Process()
    process.cmd = [binary] + args.options.split()
    system.cpu.workload = process
    system.cpu.createThreads()
    return system

# banked_scratchpad <system> <value>: the generic machine's scratchpad, banks interleaved over the range. The
# interleave is no finer than cache_line_size: an access of a whole line in two banks has no destination on the bus
# (gem5's fatal "Unable to find destination for [0:0x40]" at 32 bytes).
def banked_scratchpad(system, value):
    system.cpu.dcache_port = system.membus.cpu_side_ports
    multi_banked_spm = MultiBankMemorySystem(
        system.membus.mem_side_ports, system.mem_ranges[0],
        num_banks=value("vpu_spad_banks", "banks of the scratchpad"),
        granule_size=value("vpu_spad_bank_interleave_bytes", "bytes of a bank before the next"),
        total_bandwidth=f"{value('vpu_spad_bandwidth_gb_per_s', 'bandwidth of all banks')}GB/s",
        latency=f"{value('vpu_spad_bank_latency_ns', 'latency of a bank')}ns")
    system.mem_ctrls = multi_banked_spm.get_ctrls()

# multiport_scratchpad <system> <value>: a scratchpad of one MultiPortScratchpad. The CPU's data port goes to it directly (behind the bus one layer refuses a second
# packet a bus cycle, noncoherent_xbar.cc:115, xbar.cc:197). A sublane holds a word of 32 bits of each row of a
# register's width. An unmasked strided load reads a register's elements in one access, which takes as many load ports as
# elements it has in its fullest sublane: one where the stride is an odd number of words.
def multiport_scratchpad(system, value):
    system.cpu.ArchISA.strided_load_one_access = True
    system.spad = MultiPortScratchpad(range=system.mem_ranges[0],
                                      load_ports=value("vpu_spad_load_ports", "load_ports"),
                                      store_ports=value("vpu_spad_store_ports", "store_ports"),
                                      access_ports=value("vpu_spad_access_ports", "access_ports"),
                                      sublanes=value("vpu_vector_length_bits", "the CPU's VLEN") // 32,
                                      latency=value("vpu_spad_latency_cycles", "latency"))
    system.cpu.dcache_port = system.spad.port
    system.membus.mem_side_ports = system.spad.port

def simulate(system):
    root = Root(full_system=False, system=system)
    m5.instantiate()
    start_time = time.time()
    exit_event = m5.simulate()

    if exit_event.getCause() != "exiting with last active thread context":
        exit(1)
    end_time = time.time()
    elapsed_seconds = end_time - start_time
    print(f"Simulation time: {elapsed_seconds:.6f} seconds")

# Run as gem5's script, not imported by another machine's: this is the generic machine, which times a model only as a
# stand-in. A warning on stderr says so; nothing the run writes to m5out changes.
if __name__ == "__m5_main__":
    print("warning: examples/tpu/gem5 is the generic machine; time a model with its own machine, "
          "examples/<model>/gem5 (e.g. examples/tpuv6e/gem5)", file=sys.stderr)
    simulate(machine(arguments(), split_pool, banked_scratchpad))
