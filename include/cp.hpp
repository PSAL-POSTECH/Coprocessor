// cp: the header a model includes. A model is built from these parts, outside in:
//
//   Model                        model.hpp       one per instance; routes each insn to its unit
//     Unit                       unit.hpp        a member of the model (MXU, SFU, ...); cycle()
//       insns()                  queue.hpp       Queue<Insn>: the instructions the unit was given
//       Width, Queue, Pipeline   width.hpp, ...  its timing parts; Block (block.hpp) is their base
//       Counter                  counter.hpp     one statistic of the unit
//     Params, ExecContext, Insn  params.hpp, ... what the simulator hands in: keys; registers and
//                                                memory; the instruction
//
//   Instance, export             instance.hpp, export.hpp: the C boundary's side, not used to
//                                write a model. Bodies that are not templates are in src/cp.cc.
#pragma once

#include "cp/model.hpp"
#include "cp/unit.hpp"

#include "cp/block.hpp"
#include "cp/width.hpp"
#include "cp/queue.hpp"
#include "cp/pipeline.hpp"
#include "cp/counter.hpp"

#include "cp/params.hpp"
#include "cp/exec_context.hpp"
#include "cp/insn.hpp"

#include "cp/instance.hpp"
#include "cp/export.hpp"
