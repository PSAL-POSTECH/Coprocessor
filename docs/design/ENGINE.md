# cp engine: exact semantics of the cycle()-function framework

The engine is `include/cp.hpp` (which includes `include/cp/*.hpp`) and `src/cp.cc`, namespace `cp`. It sits behind the C
ABI of `include/coprocessor.h` (`CP_ABI_VERSION 14`, `include/coprocessor.h:12`). This page is the record of its rules.
Each rule cites the code that makes it true, as `path:line`; a gem5 line is in `src/cpu/minor/execute.cc` of the gem5
branch `cp-abi14`, cited as `execute.cc:N`.

Labels:
- **FACT**: read in the code or pinned by a test (cited).
- **DERIVED**: worked out by hand from the cited code; not run.

## 1. The model

A model is a `cp::Model` whose members are `cp::Unit`s. A unit:
- registers its encodings with `register_insn` (`include/cp/unit.hpp:50`);
- holds blocks as members (`cp::Port`, `cp::Queue<T>`, `cp::Pipeline<T>`), counters (`cp::Counter`) and plain copyable
  members;
- writes `cycle()` (`unit.hpp:43`), which is everything that moves;
- calls `complete(insn)` when an instruction is done (`unit.hpp:57`), `fail(insn, why, exit_code = 1)` when it never can
  be: a wrong field, an order the program got wrong (`unit.hpp:62`). A wrong program is accepted and ends in a fault,
  never refused (`unit.hpp:39-41`).

The framework routes each instruction to its owner's built-in queue `insns()`, runs every `cycle()` and then every
block's `cycle()` (`src/cp.cc:361-369`), answers `ready(id)` from `complete()` (`cp.cc:371-374`), reports the counters
(section 6), and on a functional host runs the same cycles until the instruction completes (section 5). Nothing happens at
issue except the push into `insns()` (`cp.cc:345-352`).

The owner of an instruction is the first unit, in construction order, with an encoding that matches it
(`cp.cc:402-410`). An instruction no unit owns is not accepted by `can_accept` (`cp.cc:342`); issuing or executing it ends
the run: `cp: instruction %08x has no unit` (`cp.cc:437`).

## 2. Timing semantics

One cycle t of the timing simulator calls, in this order (`include/coprocessor.h:93`): `tick(t)`, then `ready`, `commit`
and `squash`, then `can_accept` and `issue`. In gem5's MinorCPU (FACT, `execute.cc:1735-1736` the per-cycle tick hook and
the ready poll, `:1767-1787` the commit stage, `:1807` the issue stage) the tick and the ready poll come first in the
Execute stage's evaluation, then commit, then issue.

| call | what the framework does |
|---|---|
| `tick(t)` | **(1)** `cycle()` of every unit, in construction order. **(2)** `cycle()` of every block of every unit, in construction order (`cp.cc:361-369`): a Pipeline advances one stage or holds; a Queue and a Port do nothing (their availability is kept per cycle number). Blocks never touch each other here. |
| `can_accept(insn, t)` | `owner != null && owner.valid(Insn{insn}) && !owner.insns().full()` (`cp.cc:339-343`). `valid()` is flow control only (an RTL ready), never a check of the program. Declared `const`; it sets only the clock. |
| `issue(insn, id, t)` | `owner.insns().push(Insn{insn, id})`; returns `Unknown`, always (`cp.cc:345-352`). A full `insns()` here aborts: `cp: instruction %08x issued to %s while its insns() was full` (`cp.cc:441-448`), because the simulator issued without asking. |
| `ready(id, t)` | `id` is in `done_` (`cp.cc:371-374`). `complete()` in `cycle()` makes it true in the same cycle. |
| `commit(insn, id, t)` | A faulted `id` prints its `why` and exits with its `exit_code`; else `id` is erased from `done_` (`cp.cc:450-466`). |
| `squash(first, t)` | Section 2.1. |
| `reset()` | Every block `clear()`s (queues including `insns()`, pipelines, widths), then each unit's `reset()`; then `done_`, the faults, the clock, the functional host's ids and the trace state (`cp.cc:376-390`). `Model::configure` runs every unit's `configure`, reads `cp_trace`, and ends with `reset()` (`cp.cc:317-321`). Counters are not touched by a reset (`include/coprocessor.h:60-62`). |

The simulator's side of the same calls (FACT, gem5 branch `cp-abi14`):
- the tick hook calls `tick(now)` once in every cycle, in flight or not, if the descriptor has `tick`
  (`execute.cc:599-605`); the model's `cp::Instance` always provides it (`include/cp/export.hpp:35`);
- `issue` returns `Unknown`, so gem5 requires a `ready` entry (`execute.cc:834-840`), polls it for every such
  instruction (`execute.cc:618-642`), holds the instruction's commit until it is true (`execute.cc:1575`), and marks its
  destination registers predictable only then (`execute.cc:630-631`). An instruction that reads them may issue in the
  cycle `ready` first answers true (the poll comes before the issue stage);
- a model's `can_accept` is asked before `issue` in the same cycle, and a unit that already holds
  `coprocessorMaxInFlight` instructions is not asked (`execute.cc:810-826`);
- `commit` is called when the instruction's own execution at commit raised no fault (`execute.cc:1246`);
- `squash` is called with the id of the oldest instruction still in the model's in-flight list, and the list is emptied
  (`execute.cc:657-666`). It is called on a stream change (`execute.cc:339`), on a fault at commit (`execute.cc:1251`),
  and when an instruction leaves the in-order queue while still first in the list (`execute.cc:1661-1668`).

### 2.1 Squash and copies

`cp::Instance` copies the whole model before every `issue` (`include/cp/instance.hpp:74-78`). `squash(first, t)` finds the
first issued instruction with id >= `first`, puts its copy back, drops it and every later one, and runs again, on the
copy, `tick(c)` for every cycle c from the issue cycle + 1 to t, with each `commit` that was made in cycle c after
`tick(c)` (`instance.hpp:80-106`). Commits are remembered only while an instruction is in flight
(`instance.hpp:108-128`). A squash that finds no such instruction does nothing (`instance.hpp:86-88`).
`cp::Model::replaying()` is true while that replay runs (`instance.hpp:98-105`, `include/cp/model.hpp:62`): the commit
trace line is not printed then (`cp.cc:494-496`). Test: the statistics of a model that issued a wrong path over four
cycles and squashed it four cycles later are those of a model that never issued it (`tests/contract/counters.cc:212-228`);
gem5 side: `tests/contract/run.sh:207-216`.

What the squash needs from a model (the rules written on `Unit`, `unit.hpp:19-22`; DERIVED from the copy above):
- all mutable state is copied by value on assignment: no pointer or reference to model state, no pointer to state
  outside the model; units never read each other;
- `cycle()` is a function of model state and `now()` only, and moves only when it has work;
- time spent waiting lives in a Pipeline, a Queue or a Port, not in a countdown on a plain member (section 5);
- side effects happen only inside `functional()` code, which never runs on gem5 (`cp.cc:280`), and printing is skipped
  while `replaying()`.

### 2.2 Offset registration and its check

- A `Unit` stores `to_model_`, the offset to its model, and the model stores each unit's offset (`cp.cc:250-254`). A
  `Block` stores `to_owner_` and enlists its offset in its unit (`cp.cc:155-158`); a `Counter` made with a unit enlists
  itself too (`cp.cc:142-145`). Copies are implicit, so no constructor runs again, and offsets stay valid in every copy.
- `Instance::configure` calls `check_layout(sizeof(M))` before and after `model.configure`, so blocks made in `configure`
  (for example in a `std::optional` member) are checked too (`instance.hpp:197-202`). `Model::check_layout` throws if a
  unit, or a block or counter of a unit, lies outside `[this, this + sizeof(M))` (`cp.cc:412-431`): `cp: a block or counter
  of <UNIT> lies outside the model object` (blocks in a `std::vector` member, for example), `cp: unit <UNIT> is not a
  member of the model`. `create` reports it as its error string (`instance.hpp:37-48`).
- A model that is not copy-constructible and copy-assignable (a reference member, for example) fails at compile time
  (`instance.hpp:28-29`). A raw pointer to a sibling compiles, and in a copy points at the original: the rule in 2.1
  forbids it; no check can.
- The functional host is a raw pointer, `ctx_`, set only inside `Model::execute` and cleared on exit, also on a throw
  (`cp.cc:323-337`).
- Names (a unit's, a model's, a block's label, a counter's made with a unit) are interned in a set allocated once and never
  destroyed, so every `const char *` that a counter or gem5 holds stays valid in every copy and at exit (`cp.cc:41-46`).
  A counter made with a group string and a name keeps the pointers given: they must outlive the model
  (`include/cp/counter.hpp:10-11`).

## 3. Per-cycle order and the visibility table

Per cycle t: `cycle()` of all units, then `cycle()` of all blocks, then the simulator's `ready / commit / squash /
can_accept / issue` at t.

| event at t | by | first seen by |
|---|---|---|
| `issue(insn, t)` pushes into `insns()` | simulator | `tick(t+1)` (a push is visible from t + 1: `queue.hpp:16-19`) |
| `q.push(row)` at t | user | `tick(t+1)`: `length()`, `front()`, `pop()` of t do not see it |
| `q.pop()` at t | user | its slot: `full()` / `available()` from `tick(t+1)`; for `insns()`, `can_accept(t+1)` (`queue.hpp:87-91`, `126-138`) |
| per-cycle limit: `per_cycle` pushes at t | user / simulator | `full()` for the rest of t; `available()` counts afresh from `tick(t+1)` |
| `p.push(row)` at t | user | the same tick's block `cycle()` ages the row to 1 (`pipeline.hpp:141-148`) |
| a row reaches age `op_lat` at the block's `cycle()` of t | pipeline | `length()`, `front()`, `pop()` from `tick(t+1)` (`pipeline.hpp:93-95`) |
| `p.pop()` at t | user | `available()` at once, unless the next row is also finished (it cannot be: ages differ) |
| finished head not taken in the unit's `cycle()` | user | the block's `cycle()` holds the whole pipeline (`pipeline.hpp:141-148`, `129-131`) |
| `port.utilize(n)` at t | user | `available()` lower for the rest of t; the full width again from `tick(t+1)` (`cp.cc:191-209`) |
| `complete(insn)` in `cycle()` | user | `ready(id, t)` true; the functional host's `execute` returns after `tick(t)` (`cp.cc:270-273`, `233-248`) |
| plain member written in `cycle()` | user | at once, in this unit: later code in `cycle()`, and `valid()` at `can_accept(t)` |
| `functional()` code in `cycle()` | user | the host's registers and memory, at once |

**Throughput of a queue (DERIVED from `queue.hpp:87-91`, a unit that pops every visible row each cycle).** Rows pushed at
t are all popped at t+1, and a slot a pop frees at t+1 still counts as taken in t+1, so with depth d and limit W the
accepts per cycle follow `p_t = min(W, d - p_{t-1})`. Depth 2W with limit W sustains exactly W a cycle; a depth alone
gives bursts (depth d alone: d, 0, d, 0, ...).

| `insns().configure(d, W)` | accepts per cycle |
|---|---|
| default `(2, 1)` (`cp.cc:253`) | 1 1 1 1 ... |
| `(4, 2)` | 2 2 2 2 ... |
| `(3, 2)` | 2 1 2 1 ... |

Consequences (DERIVED):

| path | issue at t, ready at |
|---|---|
| `cycle()` pops and completes at once | t+1 |
| pops into a Pipeline of latency L, completes on `pop` | t+1+L |
| n beats through a 1-wide Port, completing on the last | t+n (FACT, `tests/contract/route_once.cc:65`: four beats issued in cycle 1 are ready in 5, in a copy, an assigned copy and the original) |
| `insns()` at its default | one accept a cycle sustained, no burst |

## 4. The blocks: exact semantics

### `Port(unit, name, width)`

- `available()` = width - utilized at `now()`; `[[nodiscard]] utilize(n)` takes n and returns true, or, past
  `available()`, takes nothing and returns false: the work waits (`cp.cc:191-209`). `utilize(0)` returns true and moves
  nothing. No statistic.
- `width()` / `set_width()` in configure (`UNLIMITED` allowed; 0 throws `std::invalid_argument`, `cp.cc:184-189`).

### `Queue<T>(unit, name)`

- `configure(capacity, per_cycle = UNLIMITED)`: both at least 1, else `std::invalid_argument` (which `create` reports);
  it empties the queue (`queue.hpp:66-75`).
- `length()` = size - pushed at now. `available()` = `min(capacity - size - freed at now, per_cycle - pushed at now)`,
  `UNLIMITED`-safe. `full()` = `available() == 0`. `size()` counts every row held (`queue.hpp:78-91`).
- `[[nodiscard]] push(row)` when full returns false and leaves the row with the caller. `front()` / `pop()` with
  `length() == 0` abort: `cp: <UNIT>.<name> read with no visible row in cycle <T>` (`queue.hpp:150-155`, `cp.cc:172-176`).
- `insns()` is a `Queue<Insn>` named `insns`, configured `(2, 1)` by the `Unit` constructor (`cp.cc:253`); a unit overrides
  it in `configure`.

### `Pipeline<T>(unit, name)`, gem5 MinorFU (`op_lat` = latency, `issue_lat` = interval)

- `configure(op_lat, issue_lat)`, each 1 ... `UINT32_MAX`, else `std::invalid_argument` (`pipeline.hpp:63-72`); empties
  the stages.
- `available() = !blocked && (!pushed || now - last_push >= issue_lat)` (`pipeline.hpp:75-77`); `blocked` is the head's
  age being `op_lat` (`pipeline.hpp:129-131`).
- `[[nodiscard]] push(row)` appends `{row, age 0}`; when `!available()` it returns false and leaves the row with the caller
  (`pipeline.hpp:81-90`).
- the block's `cycle()`: not blocked and not empty, every row ages by one and a row reaching `op_lat` gets `done_at = now`;
  blocked, nothing moves (`pipeline.hpp:141-153`).
- `length() = blocked && head.done_at < now` (1 or 0); `front()` / `pop()` require it and abort with `cp: <UNIT>.<name>
  has no finished row in cycle <T>` otherwise. Only the head can be finished (`pipeline.hpp:93-95`, `134-139`).

## 5. Functional host semantics

The functional host (Spike, QEMU) calls `execute` per instruction (`include/coprocessor.h:82-83`). `Model::execute`
(`cp.cc:323-337`):

```
execute(ctx, insn):
  ctx_ = &ctx                                 # cleared on exit, also on a throw
  u = owner of insn, or abort "cp: instruction %08x has no unit"
  executing_ = Insn{insn, ++spike_id_}
  until(u, can_accept(executing_, now_))      # a slot in insns(), and valid()
  u.insns().push(executing_)
  until(u, ready(executing_.id, now_))        # complete() or fail() in some cycle()
  retire(insn, id, now_)                      # a faulted id: print its why, exit(exit_code)
until(u, done):
  while !done():
    before = u.motion_; tick(now_ + 1)
    if done() or u.motion_ != before: continue
    print "cp: <encoding> waits, and nothing in its unit moves any more: on Spike, which runs each
           instruction to its end before the next, it never ends"; exit(1)
```

(`cp.cc:233-248`.) `fail(insn, why, exit_code = 1)` completes the instruction as failed: the host prints `why` and exits
as `execute` returns (`cp.cc:275-278`, `450-466`); on gem5 it happens when the instruction commits. The generic message
above is what remains when no fault was called.

- The clock stands still between instructions: only `tick(now_ + 1)` and a timing call set it (`cp.cc:237`, `now_`).
- `execute` does not print a trace line: it calls `retire`, not `commit` (`cp.cc:331`, `354-359`).
- `functional()` is true only inside `execute` (`cp.cc:280-282`); `ctx()` called on gem5 aborts: `cp: <UNIT> asked for
  Spike's host on gem5` (`cp.cc:284-290`).

**Progress test (O(1)).** One `uint64_t motion_` per unit (`unit.hpp:89`). It is bumped by: `Queue::push` / `pop`,
`Pipeline::push` / `pop`, a pipeline `cycle()` that ages rows, a pipeline `cycle()` while the interval still runs
(`pipeline.hpp:141-153`), `Port::utilize(n > 0)`, `complete()` (`cp.cc:270-273`) and a call to `Unit::moved()`
(`unit.hpp:70-71`, `cp.cc:292`), for work that is no block's motion. A tick that leaves `done()` false and the owner's
`motion_` unchanged is stuck. Only the owner of the instruction is watched, so an endless mover in another unit cannot hide
a stuck owner (`cp.cc:233-248`).

Why sound (DERIVED): if nothing of unit u moved in tick t+1, then at t+2 no new row of u is visible, no slot is freed, no
interval ended, and a Port's availability is the same full width. Units never read each other, so `u.cycle()` at t+2 sees
what it saw at t+1, given that waiting lives in a block or is reported by `moved()`.

**Traps (`reexecute`).** When the host runs a trapped instruction again (`cp_exec_context::reexecute` is 1, Spike;
`include/coprocessor.h:44-46`), `Instance::execute` keeps a copy of the model and restores it before rethrowing, so the
re-execute runs from the state before the trap (`instance.hpp:52-67`); it costs one model copy per instruction. When
`reexecute` is 0 nothing is restored. Test: with 1 the instruction counts once after one trap and one completed execute,
with 0 its count stays (`tests/contract/reexecute.cc:80-81`).

**Messages the tests grep.**

| message | where | producer |
|---|---|---|
| `cp: vmatprep waits, and nothing in its unit moves any more` | `tests/tpuv6e/functional/run.sh:55-56` | the framework's `until`; no fault was called |
| `tpu: ...` texts (exit 1), `tpu: msa pop: ...`, `tpu: systolic ...` | `tests/tpu/functional/run.sh`, `tests/tpuv6e/functional/run.sh:47-66` | the unit's `fail()` at the head of `insns()` |
| `tpu: machine description: tpu_sfu_latency_cycles: '0' is not a pipeline depth: at least 1` | `tests/tpu/run.sh:177` | a unit's `configure()` throwing `cp::ParamError` before any block's own `std::invalid_argument` |

## 6. Statistics

**Mechanism.** Blocks hold no statistic. A statistic is a `cp::Counter(unit, name, capacity = 0)` whose `add(n)` only
grows it (`include/cp/counter.hpp`, `cp.cc:135-153`); `set_capacity` is for `configure` only. The C table lists every
counter, in unit order, as `{group = unit name, name, capacity}`, then each encoding as `{"committed", name, 0}`
(`include/coprocessor.h:60-67`, `instance.hpp:220-264`). A counter of capacity > 0 is a unit TOGSim times as
`<GROUP>.<name>`; capacity 0 is a plain count.

gem5 prints one scalar `cp.<group>.<name>` per entry under the functional unit that holds the model, turning each
character outside `[A-Za-z0-9_]` into `_`. `create` refuses (`instance.hpp:204-264`):
- a group named `committed`;
- two groups, or two counters of one group, or two encodings, that print the same name;

with these messages (pinned by `tests/contract/counters.cc:198-209`): `a counter's group is named 'committed', the name
of the commit counts`; `counters pipe.instructions and pipe.instructions are both cp.pipe.instructions as statistics`;
`groups pi.pe and pi_pe are both pi_pe as statistics`; `encodings 'array push' and 'array_push' are both
committed.array_push as statistics`.

The list is fixed at `create`; `read_stats` aborts if `counters()` changed length, group, name or capacity since
(`instance.hpp:158-175`). Counters live in the model, so a squash's copy takes back what the squashed instructions
counted, and a reset keeps them (`include/coprocessor.h:60-62`, `cp.cc:376-390`). The commit counts live in the
`Instance`, outside the model: one per encoding, incremented at every real `commit`, not in a squash's replay
(`instance.hpp:108-117`). gem5 prints each scalar relative to the last statistics reset: it reads the values at a reset
and subtracts them at a dump (gem5 `coprocessor_model.cc:96-114`).

The tpu model's list (`tests/stats/run.sh:48`): `MISC.instructions MSA.rows MSA.rows_in_flight SFU.instructions
SYSTOLIC.rows SYSTOLIC.rows_in_flight XLU.elements XLU.elements_in_flight`, and `committed.<encoding>` for each encoding.
As gem5's `stats.txt` prints it, each line prefixed `system.cpu.executeFuncUnits.funcUnits8.`:

```
cp.SYSTOLIC.rows                       20
cp.committed.systolic_input_push       5
cp.committed.systolic_pop              2
```

(`examples/tpu/README.md:1117-1122`.) `tests/stats/run.sh:66-74` pins, over `tests/stats/markers.S`, the counters of each
dump window: `cp.SYSTOLIC.rows`, `cp.committed.systolic_input_push` and `cp.committed.systolic_pop` after a reset, after
a dump, and across m5op boundaries.

## 7. Trace hook

`cp_trace: 1` in the machine description turns on a line at every issue and every commit (`cp.cc:319`). It is
`cp::Model`'s own key: `issue` and `commit` are not virtual.
- Issue line (`cp.cc:473-489`): `[cp] issue <encoding>: ` then `the first`, or `<n> cycles after the last issue, <k> in
  flight`, then the owner's `trace_queues(insn)` fragment (`unit.hpp:45-46`; the default prints nothing). The trace runs
  before the instruction's push, so the queue numbers are the state after `tick(t)`, before this instruction.
- Commit line (`cp.cc:491-500`): `[cp] commit <encoding>: <n> cycles after its issue`, not printed while `replaying()`; the
  in-flight list is still advanced then.
- The functional host's `execute` prints none (`cp.cc:331`).
