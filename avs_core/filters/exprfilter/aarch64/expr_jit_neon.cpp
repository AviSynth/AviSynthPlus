// AviSynth+.  Copyright 2026 AviSynth+ Project
// https://avs-plus.net
// http://avisynth.nl
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program; if not, write to the Free Software
// Foundation, Inc., 675 Mass Ave, Cambridge, MA 02139, USA, or visit
// http://www.gnu.org/copyleft/gpl.html .
//
// Linking Avisynth statically or dynamically with other modules is making a
// combined work based on Avisynth.  Thus, the terms and conditions of the GNU
// General Public License cover the whole combination.
//
// As a special exception, the copyright holders of Avisynth give you
// permission to link Avisynth with independent modules that communicate with
// Avisynth solely through the interfaces defined in avisynth.h, regardless of the license
// terms of these independent modules, and to copy and distribute the
// resulting combined work under terms of your choice, provided that
// every copy of the combined work is accompanied by a complete copy of
// the source code of Avisynth (the version of Avisynth used to produce the
// combined work), being distributed under the terms of the GNU General
// Public License plus this exception.  An independent module is a module
// which is not derived from or based on Avisynth, such as 3rd-party filters,
// import and export plugins, or graphical user interfaces.

// AviSynth+ Expression filter: AArch64 (NEON) code generator.
//
// The stack of the expression lives in V registers, with no memory round trip
// between the operations. The operations follow the C path (processFrame and
// SIMDProcessor in exprfilter.cpp), which is the reference on AArch64.

#include "expr_jit_neon.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <utility>

#include "../a64platform.h"

namespace {

using a64::V;
using a64::W;
using a64::X;

// general registers; x0..x3 are the parameters
constexpr X rwptrs{ 0 };
constexpr X ptroffsets{ 1 };
constexpr X niter{ 2 };
constexpr W spatialY{ 3 };
constexpr X xptr{ 4 }, xtmp{ 5 }, xstep{ 6 }, xcount{ 7 };
constexpr W wtmp{ 8 };

// scratch vector registers, never part of the stack
constexpr V vtmp{ 0 };
constexpr V vconst{ 1 };

// the allocatable ones, in the order they are used: v8..v15 last, they need saving
constexpr int POOL_SIZE = 30;
constexpr int pool[POOL_SIZE] = {
  16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
  2, 3, 4, 5, 6, 7,
  8, 9, 10, 11, 12, 13, 14, 15
};

uint32_t floatBits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

bool isIntegerStore(uint32_t op) {
  return op == opStore8 || op == opStore10 || op == opStore12 || op == opStore14 || op == opStore16;
}

float storeMax(uint32_t op) {
  return op == opStore8 ? 255.0f : op == opStore10 ? 1023.0f : op == opStore12 ? 4095.0f
    : op == opStore14 ? 16383.0f : 65535.0f;
}

// change of the stack depth; false: the operation is not supported
bool stackEffect(uint32_t op, int& effect) {
  switch (op) {
  case opLoadSrc8: case opLoadSrc16: case opLoadSrcF32:
  case opLoadConst:
  case opLoadSpatialX: case opLoadSpatialY:
  case opLoadInternalVar: case opLoadFramePropVar: case opLoadVar:
  case opDup:
    effect = 1;
    return true;
  case opSwap:
  case opSqrt: case opAbs: case opSgn: case opNeg: case opNegSign:
  case opRound: case opFloor: case opCeil: case opTrunc:
  case opStoreVar:
    effect = 0;
    return true;
  case opAdd: case opSub: case opMul: case opDiv: case opMax: case opMin:
  case opGt: case opLt: case opEq: case opNotEq: case opLE: case opGE:
  case opAnd: case opOr: case opXor:
  case opStoreVarAndDrop1:
  case opStore8: case opStore10: case opStore12: case opStore14: case opStore16: case opStoreF32:
    effect = -1;
    return true;
  case opTernary: case opClip:
    effect = -2;
    return true;
  default: // relative loads, math functions, fmod, half float
    return false;
  }
}

class Generator {
public:
  Generator(a64::Emitter& e, const std::vector<ExprOp>& ops, int numInputs, int planewidth, int lanes)
    : e(e), ops(ops), numInputs(numInputs), planewidth(planewidth), lanes(lanes) {}

  bool run() {
    if (planewidth <= 0 || (lanes != 1 && lanes != 2) || !plan())
      return false;

    a64::prologue(e, saveFp);
    loadFixedConstants();

    const int group = 4 * lanes; // pixels per iteration
    a64::Emitter::Label loop = e.newLabel(), rest = e.newLabel();
    e.cbz(niter, rest);
    e.bind(loop);
    body(lanes);
    advancePointers();
    e.subs(niter, niter, 1);
    e.b(a64::NE, loop);
    e.bind(rest);
    rowRest(group);

    a64::epilogue(e, saveFp);
    return e.finalize();
  }

private:
  typedef std::array<int, 2> Item; // registers of one stack element

  a64::Emitter& e;
  const std::vector<ExprOp>& ops;
  const int numInputs;
  const int planewidth;
  const int lanes;

  std::vector<Item> stack;
  std::vector<int> freeRegs;
  std::map<uint32_t, int> constants; // 32 bit pattern -> register with it in all four elements
  int xRampReg = -1; // int32 { 0, 1, 2, 3 }
  bool saveFp = false;

  // checks the operations and distributes the registers
  bool plan() {
    int depth = 0, maxDepth = 0;
    bool usesX = false;
    std::vector<uint32_t> wanted; // constants worth keeping in a register
    for (const ExprOp& op : ops) {
      int effect;
      if (!stackEffect(op.op, effect))
        return false;
      depth += effect;
      maxDepth = std::max(maxDepth, depth);
      switch (op.op) {
      case opLoadConst:
        wanted.push_back(op.e.uval);
        break;
      case opLoadSpatialX:
        usesX = true;
        wanted.push_back(4u);
        break;
      case opGt: case opLt: case opEq: case opNotEq: case opLE: case opGE:
      case opAnd: case opOr: case opXor: case opNeg:
        wanted.push_back(floatBits(1.0f));
        break;
      case opSgn:
        wanted.push_back(floatBits(1.0f));
        wanted.push_back(floatBits(-1.0f));
        break;
      default:
        if (isIntegerStore(op.op)) {
          wanted.push_back(floatBits(storeMax(op.op)));
          wanted.push_back(floatBits(0.0f));
          wanted.push_back(floatBits(0.5f));
        }
        break;
      }
    }

    // the stack first, then whatever is left for constants
    const int stackRegs = maxDepth * lanes;
    if (stackRegs + (usesX ? 1 : 0) > POOL_SIZE)
      return false;
    int used = stackRegs;
    if (usesX)
      xRampReg = pool[used++];
    for (uint32_t bits : wanted)
      if (used < POOL_SIZE && !constants.count(bits))
        constants[bits] = pool[used++];

    for (int i = stackRegs - 1; i >= 0; i--)
      freeRegs.push_back(pool[i]); // pop_back gives pool[0] first
    for (int i = 0; i < used; i++)
      if (pool[i] >= 8 && pool[i] <= 15)
        saveFp = true;
    return true;
  }

  void loadFixedConstants() {
    for (const auto& c : constants) {
      e.mov_imm(wtmp, c.first);
      e.dup4s(V{ c.second }, wtmp);
    }
    if (xRampReg >= 0) {
      e.zero(V{ xRampReg });
      for (int i = 1; i < 4; i++) {
        e.movz(wtmp, i);
        e.ins(V{ xRampReg }, a64::S32, i, wtmp);
      }
    }
  }

  // register with the bit pattern in all four elements: a kept one, or loaded into vconst
  V constant(uint32_t bits) {
    const auto it = constants.find(bits);
    if (it != constants.end())
      return V{ it->second };
    e.mov_imm(wtmp, bits);
    e.dup4s(vconst, wtmp);
    return vconst;
  }

  Item push(int ln) {
    Item item = { -1, -1 };
    for (int i = 0; i < ln; i++) {
      item[i] = freeRegs.back();
      freeRegs.pop_back();
    }
    stack.push_back(item);
    return item;
  }

  void release(const Item& item, int ln) {
    for (int i = ln - 1; i >= 0; i--)
      freeRegs.push_back(item[i]);
  }

  Item pop() {
    const Item item = stack.back();
    stack.pop_back();
    return item;
  }

  // byte offset of a user variable in the rwptrs area: 16 * ln bytes each
  static int variableOffset(int index, int ln) {
    return static_cast<int>(sizeof(void*)) * RWPTR_START_OF_USERVARIABLES + 16 * ln * index;
  }

  void loadPointer(int rwindex) {
    e.ldr(xptr, rwptrs, 8 * rwindex);
  }

  // 8 or 16 bit unsigned pixels as float
  void loadInteger(const ExprOp& op, int ln) {
    const Item r = push(ln);
    loadPointer(RWPTR_START_OF_INPUTS + op.e.ival);
    const bool bytes = op.op == opLoadSrc8;
    for (int i = 0; i < ln; i += 2) {
      const bool pair = i + 1 < ln; // 8 pixels in one load, else 4
      if (bytes) {
        e.ldr(pair ? a64::D64 : a64::S32, vtmp, xptr, 4 * i);
        e.uxtl(vtmp, vtmp, a64::B8);
      }
      else
        e.ldr(pair ? a64::Q128 : a64::D64, vtmp, xptr, 8 * i);
      e.uxtl(V{ r[i] }, vtmp, a64::H16);
      if (pair)
        e.uxtl2(V{ r[i + 1] }, vtmp, a64::H16);
    }
    for (int i = 0; i < ln; i++)
      e.ucvtf(V{ r[i] }, V{ r[i] });
  }

  // std::max(0, std::min(x, max)) + 0.5, truncated; NaN gives 0
  void storeInteger(uint32_t op, int ln) {
    const Item r = pop();
    const uint32_t maxValue = floatBits(storeMax(op));
    for (int i = 0; i < ln; i++) {
      const V a{ r[i] };
      e.fmin(a, a, constant(maxValue));           // keeps NaN
      e.fmaxnm(a, a, constant(floatBits(0.0f)));  // NaN -> 0
      e.fadd(a, a, constant(floatBits(0.5f)));
      e.fcvtzu(a, a);
    }
    loadPointer(RWPTR_START_OF_OUTPUT);
    for (int i = 0; i < ln; i += 2) {
      const bool pair = i + 1 < ln;
      e.xtn(vtmp, V{ r[i] }, a64::S32);
      if (pair)
        e.xtn(vtmp, V{ r[i + 1] }, a64::S32, true);
      if (op == opStore8) {
        e.xtn(vtmp, vtmp, a64::H16);
        e.str(pair ? a64::D64 : a64::S32, vtmp, xptr, 4 * i);
      }
      else
        e.str(pair ? a64::Q128 : a64::D64, vtmp, xptr, 8 * i);
    }
    release(r, ln);
  }

  // one group of ln lanes at the current pointers
  void body(int ln) {
    for (const ExprOp& op : ops) {
      switch (op.op) {
      case opLoadSrc8:
      case opLoadSrc16:
        loadInteger(op, ln);
        break;
      case opLoadSrcF32: {
        const Item r = push(ln);
        loadPointer(RWPTR_START_OF_INPUTS + op.e.ival);
        for (int i = 0; i < ln; i++)
          e.ldr(a64::Q128, V{ r[i] }, xptr, 16 * i);
        break;
      }
      case opLoadConst: {
        const Item r = push(ln);
        const V c = constant(op.e.uval);
        for (int i = 0; i < ln; i++)
          e.mov(V{ r[i] }, c);
        break;
      }
      case opLoadSpatialX: {
        const Item r = push(ln);
        e.ldr(wtmp, rwptrs, 8 * RWPTR_START_OF_XCOUNTER);
        e.dup4s(V{ r[0] }, wtmp);
        e.add4s(V{ r[0] }, V{ r[0] }, V{ xRampReg });
        for (int i = 1; i < ln; i++)
          e.add4s(V{ r[i] }, V{ r[i - 1] }, constant(4u));
        for (int i = 0; i < ln; i++)
          e.scvtf(V{ r[i] }, V{ r[i] });
        break;
      }
      case opLoadSpatialY: {
        const Item r = push(ln);
        for (int i = 0; i < ln; i++) {
          e.dup4s(V{ r[i] }, spatialY);
          e.scvtf(V{ r[i] }, V{ r[i] });
        }
        break;
      }
      case opLoadInternalVar:
      case opLoadFramePropVar: { // one float, the same for all pixels of the frame
        const Item r = push(ln);
        const int start = op.op == opLoadInternalVar ? RWPTR_START_OF_INTERNAL_VARIABLES : RWPTR_START_OF_INTERNAL_FRAMEPROP_VARIABLES;
        e.add(xtmp, rwptrs, 8 * (start + op.e.ival));
        for (int i = 0; i < ln; i++)
          e.ld1r4s(V{ r[i] }, xtmp);
        break;
      }
      case opLoadVar: {
        const Item r = push(ln);
        for (int i = 0; i < ln; i++)
          e.ldr(a64::Q128, V{ r[i] }, rwptrs, variableOffset(op.e.ival, ln) + 16 * i);
        break;
      }
      case opStoreVar:
      case opStoreVarAndDrop1: {
        const Item r = stack.back();
        for (int i = 0; i < ln; i++)
          e.str(a64::Q128, V{ r[i] }, rwptrs, variableOffset(op.e.ival, ln) + 16 * i);
        if (op.op == opStoreVarAndDrop1)
          release(pop(), ln);
        break;
      }
      case opDup: {
        const Item src = stack[stack.size() - 1 - op.e.ival];
        const Item r = push(ln);
        for (int i = 0; i < ln; i++)
          e.mov(V{ r[i] }, V{ src[i] });
        break;
      }
      case opSwap:
        std::swap(stack.back(), stack[stack.size() - 1 - op.e.ival]);
        break;
      case opAdd: case opSub: case opMul: case opDiv: case opMax: case opMin:
      case opGt: case opLt: case opEq: case opNotEq: case opLE: case opGE:
      case opAnd: case opOr: case opXor: {
        const Item t1 = pop();         // top
        const Item t2 = stack.back();  // below it, receives the result
        for (int i = 0; i < ln; i++)
          binary(op.op, V{ t2[i] }, V{ t1[i] });
        release(t1, ln);
        break;
      }
      case opTernary: { // condition > 0 ? second : top
        const Item t1 = pop(), t2 = pop();
        const Item c = stack.back();
        for (int i = 0; i < ln; i++) {
          const V r{ c[i] };
          e.fcmgt0(r, r);
          e.bsl(r, V{ t2[i] }, V{ t1[i] });
        }
        release(t1, ln);
        release(t2, ln);
        break;
      }
      case opClip: { // x lo hi: std::max(std::min(x, hi), lo)
        const Item hi = pop(), lo = pop();
        const Item x = stack.back();
        for (int i = 0; i < ln; i++) {
          binary(opMin, V{ x[i] }, V{ hi[i] });
          binary(opMax, V{ x[i] }, V{ lo[i] });
        }
        release(hi, ln);
        release(lo, ln);
        break;
      }
      case opSqrt: case opAbs: case opSgn: case opNeg: case opNegSign:
      case opRound: case opFloor: case opCeil: case opTrunc:
        for (int i = 0; i < ln; i++)
          unary(op.op, V{ stack.back()[i] });
        break;
      case opStore8: case opStore10: case opStore12: case opStore14: case opStore16:
        storeInteger(op.op, ln);
        break;
      case opStoreF32: {
        const Item r = pop();
        loadPointer(RWPTR_START_OF_OUTPUT);
        for (int i = 0; i < ln; i++)
          e.str(a64::Q128, V{ r[i] }, xptr, 16 * i);
        release(r, ln);
        break;
      }
      default:
        break; // excluded by plan()
      }
    }
  }

  // a = a op b; comparisons and logic give 1.0 or 0.0, "true" is > 0
  void binary(uint32_t op, V a, V b) {
    switch (op) {
    case opAdd: e.fadd(a, a, b); return;
    case opSub: e.fsub(a, a, b); return;
    case opMul: e.fmul(a, a, b); return;
    case opDiv: e.fdiv(a, a, b); return;
    // std::max(a, b) is a < b ? b : a, std::min(a, b) is b < a ? b : a.
    // fmax and fmin differ from these on NaN and signed zeros.
    case opMax: e.fcmgt(vtmp, b, a); e.bit(a, b, vtmp); return;
    case opMin: e.fcmgt(vtmp, a, b); e.bit(a, b, vtmp); return;
    // masks of all ones or zero, false when an operand is NaN (opNotEq: true)
    case opGt: e.fcmgt(a, a, b); break;
    case opLt: e.fcmgt(a, b, a); break;
    case opEq: e.fcmeq(a, a, b); break;
    case opNotEq: e.fcmeq(a, a, b); e.mvn(a, a); break;
    case opLE: e.fcmge(a, b, a); break;
    case opGE: e.fcmge(a, a, b); break;
    default: // opAnd, opOr, opXor
      e.fcmgt0(a, a);
      e.fcmgt0(vtmp, b);
      if (op == opAnd) e.and_(a, a, vtmp);
      else if (op == opOr) e.orr(a, a, vtmp);
      else e.eor(a, a, vtmp);
      break;
    }
    e.and_(a, a, constant(floatBits(1.0f)));
  }

  void unary(uint32_t op, V a) {
    switch (op) {
    case opSqrt: // x > 0 ? sqrt(x) : 0, also for NaN
      e.fcmgt0(vtmp, a);
      e.and_(a, a, vtmp);
      e.fsqrt(a, a);
      break;
    case opAbs: e.fabs(a, a); break;
    case opSgn: // -1, 0, 1; NaN gives 0
      e.fcmgt0(vtmp, a);
      e.fcmlt0(a, a);
      e.and_(a, a, constant(floatBits(-1.0f)));
      e.and_(vtmp, vtmp, constant(floatBits(1.0f)));
      e.orr(a, a, vtmp);
      break;
    case opNeg: // logical not: x > 0 ? 0 : 1
      e.fcmgt0(a, a);
      e.bic(a, constant(floatBits(1.0f)), a);
      break;
    case opNegSign: e.fneg(a, a); break;
    case opRound: e.frinta(a, a); break; // std::round: half away from zero
    case opFloor: e.frintm(a, a); break;
    case opCeil: e.frintp(a, a); break;
    default: e.frintz(a, a); break; // opTrunc
    }
  }

  // output pointer, xcounter and input pointers: one entry each in rwptrs
  void advancePointers() {
    for (int i = 0; i < numInputs + RWPTR_START_OF_INPUTS; i++) {
      e.ldr(xptr, rwptrs, 8 * i);
      e.ldr(xstep, ptroffsets, 8 * i);
      e.add(xptr, xptr, xstep);
      e.str(xptr, rwptrs, 8 * i);
    }
  }

  // moves the pointers back by 'back' pixels; ptroffsets: the step of one group
  void movePointersBack(int back, int group) {
    if (back == 0)
      return;
    int log2group = 0;
    while ((1 << log2group) < group)
      log2group++;
    e.movn(xcount, back - 1); // -back
    for (int i = 0; i < numInputs + RWPTR_START_OF_INPUTS; i++) {
      e.ldr(xstep, ptroffsets, 8 * i);
      e.asr(xstep, xstep, log2group); // bytes per pixel (xcounter: 1), 0 for unused inputs
      e.ldr(xtmp, rwptrs, 8 * i);
      e.madd(xtmp, xstep, xcount, xtmp);
      e.str(xtmp, rwptrs, 8 * i);
    }
  }

  // The pixels after the last whole group, as in the x86 generator (emitRowRest):
  // one more group of ceil(rest / 4) lanes. In a wide enough plane it is right
  // aligned: it starts at a multiple of 4, ends 0..3 pixels past the row end and
  // calculates some pixels again, with the same results. In a plane narrower than
  // a group it starts at 0. Reads and writes past the row end stay in the frame
  // padding.
  void rowRest(int group) {
    const int rest = planewidth % group;
    if (rest == 0)
      return;
    const int tailLanes = (rest + 3) / 4;
    if (planewidth >= group) {
      const int pos = planewidth - rest; // where the pointers are now
      const int tailX = (planewidth - tailLanes * 4 + 3) & ~3;
      movePointersBack(pos - tailX, group);
    }
    body(tailLanes);
  }
};

} // namespace

bool exprGenerateNeon(a64::Emitter& e, const std::vector<ExprOp>& ops, int numInputs, int planewidth, int lanes) {
  return Generator(e, ops, numInputs, planewidth, lanes).run();
}
