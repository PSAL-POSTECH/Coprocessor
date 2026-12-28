# The tpu machine's CPU and its functional unit pool: PyTorchSim's gem5_script/vpu_config.py on the gem5 of branch vcix.
# split_pool is the generic machine's pool, vliw_pool a VLIW TPU's.
import m5
from m5.objects import *

class MinorFPUnit(MinorFU):
    opClasses = minorMakeOpClassSet(
        [
            "FloatAdd",
            "FloatCmp",
            "FloatCvt",
            "FloatMult",
            "FloatMultAcc",
            "FloatDiv",
            "FloatMisc",
            "FloatSqrt",
            "Bf16Cvt",
        ]
    )

class MinorVecAdder(MinorFU):
    opClasses = minorMakeOpClassSet(
        [
            "SimdAdd",
            "SimdFloatAdd",
            "SimdFloatAlu",
            "SimdFloatCmp",
            "SimdShift",
            "SimdShiftAcc",
            "SimdAddAcc",
            "SimdAlu",
            "SimdCmp",
            "SimdBf16Add",
            "SimdBf16Cmp",
        ]
    )
    unit = "Vpu"

class MinorVecMultiplier(MinorFU):
    opClasses = minorMakeOpClassSet(
        [
            "SimdMult",
            "SimdFloatMult",
            "SimdMultAcc",
            "SimdMatMultAcc",
            "SimdSqrt",
            "SimdFloatMultAcc",
            "SimdFloatMatMultAcc",
            "SimdFloatSqrt",
            "SimdDotProd",
            "SimdBf16Mult",
            "SimdBf16MultAcc",
            "SimdBf16MatMultAcc",
            "SimdBf16DotProd",
        ]
    )
    unit = "Vpu"

class MinorVecDivider(MinorFU):
    opClasses = minorMakeOpClassSet(
        [
            "SimdDiv",
            "SimdFloatDiv",
        ]
    )
    unit = "Vpu"

class MinorVecReduce(MinorFU):
    opClasses = minorMakeOpClassSet(
        [
            "SimdReduceAdd",
            "SimdReduceAlu",
            "SimdReduceCmp",
            "SimdFloatReduceAdd",
            "SimdFloatReduceCmp",
        ]
    )
    unit = "Vpu"

class MinorVecLdStore(MinorFU):
    opClasses = minorMakeOpClassSet(
        [
            "SimdUnitStrideLoad",
            "SimdUnitStrideStore",
            "SimdUnitStrideMaskLoad",
            "SimdUnitStrideMaskStore",
            "SimdStridedLoad",
            "SimdStridedStore",
            "SimdIndexedLoad",
            "SimdIndexedStore",
            "SimdUnitStrideFaultOnlyFirstLoad",
            "SimdWholeRegisterLoad",
            "SimdWholeRegisterStore",
            "SimdUnitStrideSegmentedLoad",
            "SimdUnitStrideSegmentedStore",
            "SimdUnitStrideSegmentedFaultOnlyFirstLoad",
            "SimdStrideSegmentedLoad",
            "SimdStrideSegmentedStore",
        ]
    )

class MinorVecMisc(MinorFU):
    opClasses = minorMakeOpClassSet(
        [
            "SimdCvt",
            "SimdFloatCvt",
            "SimdFloatMisc",
            "SimdPredAlu",
            "SimdMisc",
            "SimdExt",
            "SimdFloatExt",
            "SimdBf16Cvt",
        ]
    )

class MinorVecConfig(MinorFU):
    opClasses = minorMakeOpClassSet(
        [
            "SimdConfig",
        ]
    )

# A VALU slot of a VLIW TPU, where any vector ALU op takes any VALU slot: every vector ALU op class of the adder,
# multiplier, divider, reduction and misc units above (vmv, vslide, vrgather, cvt, merge, sgnj).
class MinorVALU(MinorFU):
    opClasses = minorMakeOpClassSet(
        [
            "SimdAdd",
            "SimdFloatAdd",
            "SimdFloatAlu",
            "SimdFloatCmp",
            "SimdShift",
            "SimdShiftAcc",
            "SimdAddAcc",
            "SimdAlu",
            "SimdCmp",
            "SimdBf16Add",
            "SimdBf16Cmp",
            "SimdMult",
            "SimdFloatMult",
            "SimdMultAcc",
            "SimdMatMultAcc",
            "SimdSqrt",
            "SimdFloatMultAcc",
            "SimdFloatMatMultAcc",
            "SimdFloatSqrt",
            "SimdDotProd",
            "SimdBf16Mult",
            "SimdBf16MultAcc",
            "SimdBf16MatMultAcc",
            "SimdBf16DotProd",
            "SimdDiv",
            "SimdFloatDiv",
            "SimdCvt",
            "SimdFloatCvt",
            "SimdFloatMisc",
            "SimdPredAlu",
            "SimdMisc",
            "SimdExt",
            "SimdFloatExt",
            "SimdBf16Cvt",
            "SimdReduceAdd",
            "SimdReduceAlu",
            "SimdReduceCmp",
            "SimdFloatReduceAdd",
            "SimdFloatReduceCmp",
        ]
    )
    unit = "Vpu"

def fu(value, cls, key):
    return cls(opLat=value(key, f"opLat of {cls.__name__}"))

# A scalar unit: FP, two Int, IntMul, IntDiv, Pred, Mem and Misc.
def _scalar_unit(value):
    return [fu(value, MinorFPUnit, "vpu_scalar_fp_latency_cycles"),
            fu(value, MinorDefaultIntFU, "vpu_scalar_int_latency_cycles"),
            fu(value, MinorDefaultIntFU, "vpu_scalar_int_latency_cycles"),
            fu(value, MinorDefaultIntMulFU, "vpu_scalar_int_mul_latency_cycles"),
            fu(value, MinorDefaultIntDivFU, "vpu_scalar_int_div_latency_cycles"),
            fu(value, MinorDefaultPredFU, "vpu_scalar_pred_latency_cycles"),
            fu(value, MinorDefaultMemFU, "vpu_scalar_mem_latency_cycles"),
            fu(value, MinorDefaultMiscFU, "vpu_scalar_misc_latency_cycles")]

def _half(value, key, what):
    n = value(key, what)
    if n < 2 or n % 2:
        raise ValueError(f"{key}: {n} is not an even count of at least 2")
    return n // 2

# The extra integer units are last, so that every unit before them keeps its index in the statistics.
def _pool(value, vector_group):
    scalar = []
    for _ in range(value("vpu_scalar_units", "scalar units of the pool")):
        scalar += _scalar_unit(value)
    extra = [fu(value, MinorDefaultIntFU, "vpu_scalar_int_latency_cycles")
             for _ in range(value("vpu_extra_int_units", "integer units after the vector groups"))]
    return MinorFUPool(funcUnits=scalar + [MinorCoprocessorFU()] + vector_group() + vector_group() + extra)

def split_pool(value):
    alus = _half(value, "vpu_vector_alus", "vector ALUs (Adder, Multiplier, Divider, Reduce) of the pool")
    def group():
        config = [fu(value, MinorVecConfig, "vpu_vector_config_latency_cycles") for _ in range(2)]
        misc = [fu(value, MinorVecMisc, "vpu_vector_misc_latency_cycles") for _ in range(2)]
        ldst = [fu(value, MinorVecLdStore, "vpu_vector_load_store_latency_cycles") for _ in range(2)]
        alu = []
        for _ in range(alus):
            alu += [fu(value, MinorVecAdder, "vpu_vector_add_latency_cycles"),
                    fu(value, MinorVecMultiplier, "vpu_vector_mul_latency_cycles"),
                    fu(value, MinorVecDivider, "vpu_vector_div_latency_cycles"),
                    fu(value, MinorVecReduce, "vpu_vector_reduce_latency_cycles")]
        return config + misc + ldst + alu
    return _pool(value, group)

# Of two scalar units, the VALUs are funcUnits21.. and from 25 + valus / 2 (21, 22, 27 and 28 of four; 21 and 26 of two).
def vliw_pool(value):
    valus = _half(value, "vpu_valu_slots", "VALU slots of the pool")
    def group():
        return ([fu(value, MinorVecConfig, "vpu_vector_config_latency_cycles") for _ in range(2)]
                + [fu(value, MinorVecLdStore, "vpu_vector_load_store_latency_cycles") for _ in range(2)]
                + [fu(value, MinorVALU, "vpu_valu_arith_latency_cycles") for _ in range(valus)])
    return _vliw_latencies(value, _pool(value, group))

# The bits of what takes vpu_valu_latency_cycles: funct6 (and funct3) of vmerge and vmv.v, of vmv<n>r, and of the compares
# and mask operations; and the opcodes of a vector load and a vector store, whose register copies (vcpyvs, vpinvd,
# vlseg_deintrlv, vsseg_reintrlv) gem5 gives a VALU: first, as a store's nf and mop are where funct6 is. Every other operation
# takes vpu_valu_arith_latency_cycles, a move of one element (vmv.s.x, vmv.x.s) among them.
_MOVES = ((0x07, 0x7F), (0x27, 0x7F), (0x17 << 26, 0x3F << 26), (0x27 << 26 | 3 << 12, 0x3F << 26 | 7 << 12), (0x18 << 26, 0x38 << 26))

# _vliw_latencies <value> <pool>: the vector latencies, issue to a reader's issue, that the units' opLat cannot say. Minor
# clears a result from the scoreboard as it commits, so extraAssumedLat cannot make one later than its unit's opLat: a VALU is
# as deep as arithmetic takes, and a load takes its unit's cycle and the scratchpad's. The reader of a move or a load issues
# before that and commits after it: each result's returnCycle is its latency + `early`, and a VALU, the coprocessor and a
# memory unit issue `early` cycles ahead of it. A memory unit reads an address from an integer unit early too, as
# MinorDefaultMemFU has it. A vector load takes the first free unit of either memory class.
def _vliw_latencies(value, pool):
    arith = value("vpu_valu_arith_latency_cycles", "opLat of MinorVALU")
    move = value("vpu_valu_latency_cycles", "issue of a vector move to its reader's")
    spad = value("vpu_spad_latency_cycles", "latency")
    path = value("vpu_vector_load_store_latency_cycles", "opLat of MinorVecLdStore") + spad
    load = value("vpu_vector_load_latency_cycles", "issue of a vector load to its reader's")
    if not 1 <= move <= arith:
        raise ValueError(f"vpu_valu_latency_cycles: {move} is not from 1 to vpu_valu_arith_latency_cycles, {arith}")
    if not 1 <= load <= path:
        raise ValueError(f"vpu_vector_load_latency_cycles: {load} is not from 1 to the {path} cycles of the unit and the scratchpad")
    move_early, load_early = arith - move, path - load
    early = max(move_early, load_early)
    if not early:
        return pool
    units = list(pool.funcUnits)
    memory = (MinorVecLdStore, MinorDefaultMemFU)
    def all_but(*kinds):
        return [i for i, u in enumerate(units) if not isinstance(u, kinds)] + [len(units)]
    coprocessor = [i for i, u in enumerate(units) if isinstance(u, MinorCoprocessorFU)] + [len(units)]
    def timing(what, later, match=0, mask=0, relative=early):
        return MinorFUTiming(description=what, srcRegsRelativeLats=[relative], extraAssumedLat=later, match=match, mask=mask)
    for u in units:
        if isinstance(u, MinorVALU):
            u.timings = [timing("move", early - move_early, *m) for m in _MOVES] + [timing("arithmetic", early)]
            u.cantForwardFromFUIndices = all_but(MinorVALU, *memory)
        elif isinstance(u, MinorCoprocessorFU):
            u.timings = [timing("coprocessor", 0)]
            u.cantForwardFromFUIndices = all_but(MinorVALU, *memory)
        elif isinstance(u, memory):
            u.timings = [timing("memory", spad + early - load_early, relative=max(early, 1))]
            u.cantForwardFromFUIndices = coprocessor
    return pool

CORE = (
    ("vpu_fetch_lines_in_flight", "fetch1FetchLimit"),
    ("vpu_fetch_backward_delay_cycles", "fetch1ToFetch2BackwardDelay"),
    ("vpu_fetch_buffer_entries", "fetch2InputBufferSize"),
    ("vpu_decode_buffer_entries", "decodeInputBufferSize"),
    ("vpu_decode_width", "decodeInputWidth"),
    ("vpu_execute_buffer_entries", "executeInputBufferSize"),
    ("vpu_execute_width", "executeInputWidth"),
    ("vpu_issue_width", "executeIssueLimit"),
    ("vpu_commit_width", "executeCommitLimit"),
    ("vpu_memory_issue_width", "executeMemoryIssueLimit"),
    ("vpu_memory_commit_width", "executeMemoryCommitLimit"),
    ("vpu_memory_accesses_in_flight", "executeMaxAccessesInMemory"),
    ("vpu_store_buffer_stores_per_cycle", "executeLSQMaxStoreBufferStoresPerCycle"),
    ("vpu_lsq_transfer_entries", "executeLSQTransfersQueueSize"),
    ("vpu_store_buffer_entries", "executeLSQStoreBufferSize"),
    ("vpu_lsq_request_entries", "executeLSQRequestsQueueSize"),
    ("vpu_vset_stall_cycles", "vsetStallCycles"),
    ("vpu_vset_same_cycle", "vsetSameCycle"),
)

def vpu(value, pool):
    return RiscvMinorCPU(executeFuncUnits=pool(value), **{param: value(key, param) for key, param in CORE})
