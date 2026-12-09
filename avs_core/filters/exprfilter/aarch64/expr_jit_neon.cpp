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
//
// Relative pixels x[dx,dy]: the source row depends only on y, so its offset is
// calculated once per row, into a slot on the stack. A group of pixels which is
// inside the row is a plain load, else it is gathered pixel by pixel, with the
// border formula of borderIndex() (any distance).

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
// relative loads
constexpr X xrow{ 9 }, xaddr{ 13 }, xindex{ 11 }, xx{ 10 };
constexpr X xmath{ 12 }; // address of the math constants
constexpr W wx{ 10 }, windex{ 11 };
constexpr W wb1{ 14 }, wb2{ 15 }, wb3{ 16 }; // scratch of borderIndex()

// scratch vector registers, never part of the stack
constexpr V vtmp{ 0 };
constexpr V vconst{ 1 };
constexpr V vpos{ 2 };

// the allocatable ones, in the order they are used: v8..v15 last, they need saving
constexpr int POOL_SIZE = 29;
constexpr int pool[POOL_SIZE] = {
  16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
  3, 4, 5, 6, 7,
  8, 9, 10, 11, 12, 13, 14, 15
};

// Constants of the math functions, the same values as the x86 table (logexpconst in
// exprfilter.cpp), where their origin is given. Four elements each, for ldr q.
#define MC_LIST(X) \
  X(absmask, 0x7FFFFFFFu) X(signmask, 0x80000000u) X(c7F, 0x7Fu) \
  X(min_norm_pos, 0x00800000u) X(inv_mant_mask, ~0x7F800000u) \
  X(one, F(1.0f)) X(minusone, F(-1.0f)) X(half, F(0.5f)) \
  X(exp_hi, F(88.3762626647949f)) X(exp_lo, F(-88.3762626647949f)) X(log2e, F(1.44269504088896341f)) \
  X(exp_C1, F(0.693359375f)) X(exp_C2, F(-2.12194440e-4f)) \
  X(exp_p0, F(1.9875691500E-4f)) X(exp_p1, F(1.3981999507E-3f)) X(exp_p2, F(8.3334519073E-3f)) \
  X(exp_p3, F(4.1665795894E-2f)) X(exp_p4, F(1.6666665459E-1f)) X(exp_p5, F(5.0000001201E-1f)) \
  X(sqrthf, F(0.707106781186547524f)) \
  X(log_p0, F(7.0376836292E-2f)) X(log_p1, F(-1.1514610310E-1f)) X(log_p2, F(1.1676998740E-1f)) \
  X(log_p3, F(-1.2420140846E-1f)) X(log_p4, F(+1.4249322787E-1f)) X(log_p5, F(-1.6668057665E-1f)) \
  X(log_p6, F(+2.0000714765E-1f)) X(log_p7, F(-2.4999993993E-1f)) X(log_p8, F(+3.3333331174E-1f)) \
  X(invpi, 0x3ea2f983u) X(rintf, 0x4b400000u) \
  X(pi1, 0x40490000u) X(pi2, 0x3a7da000u) X(pi3, 0x34222000u) X(pi4, 0x2cb4611au) \
  X(sinC3, 0xbe2aaaa6u) X(sinC5, 0x3c08876au) X(sinC7, 0xb94fb7ffu) X(sinC9, 0x362edef8u) \
  X(cosC2, 0xBEFFFFE2u) X(cosC4, 0x3D2AA73Cu) X(cosC6, 0xBAB58D50u) X(cosC8, 0x37C1AD76u) \
  X(atan2_rmul, 0x3ccb7ddau) X(atan2_radd, 0x3e3f4c37u) X(atan2_tmul, 0xbdc0b66du) X(atan2_tadd, 0xbeaa0d0au) \
  X(atan2_halfpi, 0x3fc90fdbu) X(atan2_pi, 0x40490fdbu) \
  X(tan_2_over_pi, 0x3f22f983u) X(tan_c0, 0x3eaaaa6fu) X(tan_c1, 0x3e0896ddu) X(tan_c2, 0x3d5ac5b2u) \
  X(tan_c3, 0x3cc8225cu) X(tan_c4, 0x3b4c6f37u) X(tan_c5, 0x3c19c679u)   X(f2p24, F(16777216.0f)) X(f2p23, F(8388608.0f)) X(inf, 0x7F800000u) X(f100, F(100.0f)) X(int23, 23u)

#define MC_ENUM(name, value) mc_##name,
enum MathConstant { MC_LIST(MC_ENUM) mc_count };
#undef MC_ENUM

struct MathTable {
  alignas(16) uint32_t v[mc_count][4];
  MathTable() {
    auto F = [](float f) { uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; };
    (void)F;
#define MC_SET(name, value) for (int i = 0; i < 4; i++) v[mc_##name][i] = value;
    MC_LIST(MC_SET)
#undef MC_SET
  }
};
#undef MC_LIST

const uint32_t* mathTable() {
  static const MathTable table; // lives as long as the library: the generated code refers to it
  return &table.v[0][0];
}

// scratch registers a math function needs, besides vtmp, vconst and vpos
int mathScratch(uint32_t op) {
  switch (op) {
  case opSin: case opCos: case opTan: return 2; // M(0..4)
  case opFmod: return 7;                        // M(0..9)
  case opExp: return 2;                         // M(0..4)
  case opLog: return 3;                         // M(0..5)
  case opPow: return 4;                         // M(0..6): log and exp from M(1); + lanes - 1
  case opAtan2: return 6;                       // M(0..8)
  default: return -1; // not a math function
  }
}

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
  case opLoadSrc8: case opLoadSrc16: case opLoadSrcF32: case opLoadSrcF16:
  case opLoadRelSrc8: case opLoadRelSrc16: case opLoadRelSrcF32: case opLoadRelSrcF16:
  case opLoadConst:
  case opLoadSpatialX: case opLoadSpatialY:
  case opLoadInternalVar: case opLoadFramePropVar: case opLoadVar:
  case opDup:
    effect = 1;
    return true;
  case opSwap:
  case opSqrt: case opAbs: case opSgn: case opNeg: case opNegSign:
  case opRound: case opFloor: case opCeil: case opTrunc:
  case opExp: case opLog: case opSin: case opCos: case opTan:
  case opStoreVar:
    effect = 0;
    return true;
  case opAdd: case opSub: case opMul: case opDiv: case opMax: case opMin:
  case opGt: case opLt: case opEq: case opNotEq: case opLE: case opGE:
  case opAnd: case opOr: case opXor:
  case opPow: case opAtan2: case opFmod:
  case opStoreVarAndDrop1:
  case opStore8: case opStore10: case opStore12: case opStore14: case opStore16: case opStoreF32: case opStoreF16:
    effect = -1;
    return true;
  case opTernary: case opClip:
    effect = -2;
    return true;
  default: // asin, acos, atan
    return false;
  }
}

bool isRelativeLoad(uint32_t op) {
  return op == opLoadRelSrc8 || op == opLoadRelSrc16 || op == opLoadRelSrcF32 || op == opLoadRelSrcF16;
}

class Generator {
public:
  Generator(a64::Emitter& e, const std::vector<ExprOp>& ops, int numInputs, int planewidth, int planeheight, int lanes)
    : e(e), ops(ops), numInputs(numInputs), planewidth(planewidth), planeheight(planeheight), lanes(lanes) {}

  bool run() {
    if (planewidth <= 0 || planeheight <= 0 || (lanes != 1 && lanes != 2) || !plan())
      return false;

    a64::prologue(e, saveFp);
    if (frameBytes)
      e.sub(a64::sp, a64::sp, frameBytes);
    loadFixedConstants();
    prepareRows();

    const int group = 4 * lanes; // pixels per iteration
    a64::Emitter::Label loop = e.newLabel(), rest = e.newLabel();
    e.cbz(niter, rest);
    e.bind(loop);
    groupBody(group);
    advancePointers();
    e.subs(niter, niter, 1);
    e.b(a64::NE, loop);
    e.bind(rest);
    rowRest(group);

    if (frameBytes)
      e.add(a64::sp, a64::sp, frameBytes);
    a64::epilogue(e, saveFp);
    return e.finalize();
  }

private:
  typedef std::array<int, 2> Item; // registers of one stack element

  a64::Emitter& e;
  const std::vector<ExprOp>& ops;
  const int numInputs;
  const int planewidth;
  const int planeheight;
  const int lanes;

  // source rows of the relative loads with dy != 0, one for each (clip, dy, border mode)
  struct Row { int clip, dy, bc, slot; }; // slot: byte offset on the stack, 16 bytes
  std::vector<Row> rows;
  int frameBytes = 0;

  std::vector<Item> stack;
  std::vector<int> freeRegs;
  std::map<uint32_t, int> constants; // 32 bit pattern -> register with it in all four elements
  int xRampReg = -1; // int32 { 0, 1, 2, 3 }
  bool usesMath = false;
  bool insideGroup = false; // body(): every relative load of the group is inside the row

  // Shared source rows (8/16 bit relative loads).
  // A kernel reads the same source row at several dx: a 5x5 box loads each of its 5 rows 5 times.
  // Loaded one by one, every load widens its pixels to float again (8 bit, two lanes: ldr, uxtl,
  // uxtl, uxtl2, ucvtf, ucvtf), and that widening, not the arithmetic, sets the speed of 8/16 bit
  // kernels. Instead, in the inside-the-row body, each such row is loaded and converted once per
  // group, at the start of the body: nv float vectors holding the pixels x + lo .. x + lo + 4*nv - 1
  // (all the dx of the row plus the group width). A load at dx is then, per lane, one ext of two
  // neighbouring vectors (pixel offset k = 4*lane + dx - lo: vectors k/4 and k/4+1, shifted by
  // k%4 elements), or a mov when k is a multiple of 4. The scale_inputs conversion and the :k row
  // filler (source row off screen) are applied once to the row vectors too.
  // The window is extended to the left (lo <= smallest dx) so that it ends exactly at the last
  // pixel needed: nothing is read past it, which matters on the last row when pitch == width;
  // groupBody's inside test covers the whole window.
  // Key: (clip, dy, border mode, load type, conversion, filler). Only rows with two or more loads,
  // and only as many as fit in the registers left after the stack and the math scratch (they take
  // precedence over cached constants); the others load as before. Float rows are not shared (not
  // tried: a float load is a plain ldr, nothing to save but the load itself).
  // RPi 5, 1080p 8 bit: box5 16.8 -> 11.7..12.7 ms (1.44-1.68x), Sobel 11.0 -> 8.6..9.1 (1.26-1.45x).
  struct HoistedRow {
    int clip, dy, bc;
    uint32_t op;
    ExprLoadConv conv;
    float filler;
    int minDx, maxDx, loads;
    int lo, nv;
    std::vector<int> regs;
  };
  std::vector<HoistedRow> hoisted;

  static bool sameRow(const HoistedRow& h, const ExprOp& op) {
    return h.clip == op.e.ival && h.dy == op.dy && h.bc == op.bc && h.op == op.op
      && h.conv.sub == op.conv.sub && h.conv.mul == op.conv.mul && h.conv.add == op.conv.add
      && h.conv.add_uv == op.conv.add_uv && (op.bc != borderConstant || h.filler == op.filler);
  }

  const HoistedRow* findHoisted(const ExprOp& op) const {
    for (const HoistedRow& h : hoisted)
      if (sameRow(h, op) && !h.regs.empty())
        return &h;
    return nullptr;
  }
  std::vector<int> mathRegs; // scratch of the math functions
  bool saveFp = false;

  // checks the operations and distributes the registers
  bool plan() {
    int depth = 0, maxDepth = 0;
    bool usesX = false;
    int scratch = -1; // for the math functions
    std::vector<uint32_t> wanted; // constants worth keeping in a register
    for (const ExprOp& op : ops) {
      int effect;
      if (!stackEffect(op.op, effect))
        return false;
      depth += effect;
      maxDepth = std::max(maxDepth, depth);
      scratch = std::max(scratch, mathScratch(op.op) + (op.op == opPow ? lanes - 1 : 0)); // powSource
      if (isRelativeLoad(op.op)) {
        if (op.dy != 0 && !findRow(op)) {
          rows.push_back({ op.e.ival, op.dy, op.bc, frameBytes });
          frameBytes += 16;
        }
        if (op.conv.sub != 0.0f) wanted.push_back(floatBits(op.conv.sub));
        if (op.conv.mul != 1.0f) wanted.push_back(floatBits(op.conv.mul));
        if (op.conv.add != 0.0f) wanted.push_back(floatBits(op.conv.add));
        if (op.conv.add_uv != 0.0f) wanted.push_back(floatBits(op.conv.add_uv));
        if (op.bc == borderConstant) {
          wanted.push_back(floatBits(op.filler));
          if (op.dx != 0) {
            usesX = true;
            wanted.push_back(static_cast<uint32_t>(planewidth - 1));
          }
        }
      }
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
    if (stackRegs + std::max(scratch, 0) + (usesX ? 1 : 0) > POOL_SIZE)
      return false;
    int used = stackRegs;
    usesMath = scratch >= 0;
    mathRegs = { vtmp.n, vconst.n, vpos.n };
    for (int i = 0; i < scratch; i++)
      mathRegs.push_back(pool[used++]);
    if (usesX)
      xRampReg = pool[used++];

    // 8/16 bit source rows with at least two relative loads, as many as fit. Not 16 bit float: hoisting its rows
    // (fcvtl in place of uxtl + ucvtf) measured the same on the RPi 5, 4K "x[-1,0] x[1,0] + x 2 * + 0.25 *" 15.9 ms
    for (const ExprOp& op : ops) {
      if (op.op != opLoadRelSrc8 && op.op != opLoadRelSrc16)
        continue;
      HoistedRow* h = nullptr;
      for (HoistedRow& c : hoisted)
        if (sameRow(c, op)) h = &c;
      if (!h) {
        hoisted.push_back({ op.e.ival, op.dy, op.bc, op.op, op.conv, op.filler, op.dx, op.dx, 0, 0, 0, {} });
        h = &hoisted.back();
      }
      h->minDx = std::min(h->minDx, op.dx);
      h->maxDx = std::max(h->maxDx, op.dx);
      h->loads++;
    }
    for (HoistedRow& h : hoisted) {
      const int hi = h.maxDx + 4 * lanes; // one past the last pixel
      h.nv = (hi - h.minDx + 3) / 4;
      h.lo = hi - 4 * h.nv; // extended to the left: nothing read past the last pixel needed
      if (h.loads < 2 || used + h.nv > POOL_SIZE)
        continue;
      for (int k = 0; k < h.nv; k++)
        h.regs.push_back(pool[used++]);
    }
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
    if (usesMath) {
      const uint64_t address = reinterpret_cast<uintptr_t>(mathTable());
      e.movz(xmath, static_cast<int>(address & 0xFFFF));
      for (int shift = 16; shift < 64; shift += 16)
        e.movk(xmath, static_cast<int>((address >> shift) & 0xFFFF), shift);
    }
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

  // the bytes (8 bit) or words in vtmp: 8 values for two lanes, 4 for one
  // half: 16 bit float pixels in vtmp, converted to float (fcvtl, fcvtl2: exact), not integers
  void widen(const Item& r, int i, bool pair, int bytesPerPixel, bool half = false) {
    if (half) {
      e.fcvtl(V{ r[i] }, vtmp);
      if (pair)
        e.fcvtl2(V{ r[i + 1] }, vtmp);
      return;
    }
    if (bytesPerPixel == 1)
      e.uxtl(vtmp, vtmp, a64::B8);
    e.uxtl(V{ r[i] }, vtmp, a64::H16);
    if (pair)
      e.uxtl2(V{ r[i + 1] }, vtmp, a64::H16);
  }

  // pixels at xptr as float; bytesPerPixel 1, 2 (unsigned integers) or 4 (float); half: 2 byte 16 bit floats
  void loadAtPointer(const Item& r, int ln, int bytesPerPixel, bool half = false) {
    if (bytesPerPixel == 4) {
      for (int i = 0; i < ln; i++)
        e.ldr(a64::Q128, V{ r[i] }, xptr, 16 * i);
      return;
    }
    for (int i = 0; i < ln; i += 2) {
      const bool pair = i + 1 < ln; // 8 pixels in one load, else 4
      const a64::Elem size = bytesPerPixel == 1 ? (pair ? a64::D64 : a64::S32) : (pair ? a64::Q128 : a64::D64);
      e.ldr(size, vtmp, xptr, 4 * bytesPerPixel * i);
      widen(r, i, pair, bytesPerPixel, half);
    }
    if (!half)
      for (int i = 0; i < ln; i++)
        e.ucvtf(V{ r[i] }, V{ r[i] });
  }

  // d = n + value
  void addConstant(W d, W n, int value) {
    if (value >= 0 && value < 4096) e.add(d, n, value);
    else if (value < 0 && value > -4096) e.sub(d, n, -value);
    else {
      e.mov_imm(wb1, static_cast<uint32_t>(value));
      e.add(d, n, wb1);
    }
  }

  void addConstant(X d, X n, int value) {
    if (value >= 0 && value < 4096) e.add(d, n, value);
    else if (value < 0 && value > -4096) e.sub(d, n, -value);
    else {
      e.mov_imm(wb1, static_cast<uint32_t>(value < 0 ? -value : value)); // zero extended
      if (value < 0) e.sub(d, n, X{ wb1.n });
      else e.add(d, n, X{ wb1.n });
    }
  }

  // v = borderIndex(v, n, bc): source index of a position which may be off-screen
  void emitBorderIndex(W v, int n, int bc) {
    if (bc == borderClamp || bc == borderConstant) {
      e.cmp(v, 0);
      e.csel(v, a64::wzr, v, a64::LT);
      e.mov_imm(wb1, static_cast<uint32_t>(n - 1));
      e.cmp(v, wb1);
      e.csel(v, wb1, v, a64::GT);
      return;
    }
    if (bc == borderReflect101 && n == 1) {
      e.mov(v, a64::wzr);
      return;
    }
    const int period = bc == borderWrap ? n : bc == borderMirror ? 2 * n : 2 * n - 2;
    // v = v modulo period, 0..period-1
    e.mov_imm(wb1, static_cast<uint32_t>(period));
    e.sdiv(wb2, v, wb1);
    e.msub(v, wb2, wb1, v);
    e.add(wb2, v, wb1);
    e.cmp(v, 0);
    e.csel(v, wb2, v, a64::LT);
    if (bc == borderWrap)
      return;
    // mirrored second half: period - 1 - v (:m) or period - v (:r)
    e.mov_imm(wb2, static_cast<uint32_t>(bc == borderMirror ? period - 1 : period));
    e.sub(wb2, wb2, v);
    e.mov_imm(wb3, static_cast<uint32_t>(n));
    e.cmp(v, wb3);
    e.csel(v, wb2, v, a64::GE);
  }

  const Row* findRow(const ExprOp& op) const {
    for (const Row& row : rows)
      if (row.clip == op.e.ival && row.dy == op.dy && row.bc == op.bc)
        return &row;
    return nullptr;
  }

  // per row: slot + 0: offset of the source row in bytes; borderConstant: slot + 8:
  // all ones when the source row is on screen, else zero
  void prepareRows() {
    for (const Row& row : rows) {
      addConstant(windex, spatialY, row.dy);
      if (row.bc == borderConstant) {
        e.mov_imm(wb1, static_cast<uint32_t>(planeheight));
        e.movn(wb2, 0);
        e.cmp(windex, wb1);
        e.csel(wb3, wb2, a64::wzr, a64::LO); // unsigned: negative is off screen too
        e.str(wb3, a64::sp, row.slot + 8);
      }
      emitBorderIndex(windex, planeheight, row.bc);
      e.sub(windex, windex, spatialY);
      e.sxtw(xindex, windex);
      e.ldr(xtmp, rwptrs, 8 * (RWPTR_START_OF_STRIDES + row.clip));
      e.mul(xtmp, xtmp, xindex);
      e.str(xtmp, a64::sp, row.slot);
    }
  }

  // gather one group pixel by pixel; xptr: the current position in the source row
  void gather(const ExprOp& op, const Item& r, int ln, int bytesPerPixel, bool half = false) {
    const int shift = bytesPerPixel == 4 ? 2 : bytesPerPixel - 1;
    const a64::Elem elem = bytesPerPixel == 1 ? a64::B8 : bytesPerPixel == 2 ? a64::H16 : a64::S32;
    e.ldr(wx, rwptrs, 8 * RWPTR_START_OF_XCOUNTER);
    e.sub(xrow, xptr, xx, a64::SH_LSL, shift); // position 0 of the source row
    const int count = 4 * ln;
    for (int k = 0; k < count; k++) {
      addConstant(windex, wx, op.dx + k);
      emitBorderIndex(windex, planewidth, op.bc);
      e.add(xaddr, xrow, xindex, a64::SH_LSL, shift);
      if (bytesPerPixel == 4)
        e.ld1lane(elem, V{ r[k / 4] }, k & 3, xaddr);
      else {
        // 8 pixels (two lanes) or 4 are collected in vtmp, then widened
        e.ld1lane(elem, vtmp, k & 7, xaddr);
        if ((k & 7) == 7 || k == count - 1)
          widen(r, k / 8 * 2, (k & 7) == 7, bytesPerPixel, half);
      }
    }
    if (bytesPerPixel != 4 && !half)
      for (int i = 0; i < ln; i++)
        e.ucvtf(V{ r[i] }, V{ r[i] });
  }

  void loadRelative(const ExprOp& op, int ln) {
    const Item r = push(ln);
    if (insideGroup) {
      if (const HoistedRow* h = findHoisted(op)) {
        for (int i = 0; i < ln; i++) {
          const int k = 4 * i + op.dx - h->lo; // first pixel of lane i in the row window
          const V a{ h->regs[k / 4] };
          if (k % 4 == 0)
            e.mov(V{ r[i] }, a);
          else
            e.ext(V{ r[i] }, a, V{ h->regs[k / 4 + 1] }, 4 * (k % 4));
        }
        return;
      }
    }
    const int bytesPerPixel = op.op == opLoadRelSrc8 ? 1 : (op.op == opLoadRelSrc16 || op.op == opLoadRelSrcF16) ? 2 : 4;
    const bool half = op.op == opLoadRelSrcF16;
    const Row* row = op.dy != 0 ? findRow(op) : nullptr;
    loadPointer(RWPTR_START_OF_INPUTS + op.e.ival);
    if (row) {
      e.ldr(xtmp, a64::sp, row->slot);
      e.add(xptr, xptr, xtmp);
    }

    if (op.dx == 0 || insideGroup) {
      // like a normal load, no horizontal border (groupBody checked the whole group)
      if (op.dx != 0)
        addConstant(xptr, xptr, op.dx * bytesPerPixel);
      loadAtPointer(r, ln, bytesPerPixel, half);
      convert(op.conv, r, ln);
    }
    else {
      const int count = 4 * ln;
      a64::Emitter::Label edge = e.newLabel(), done = e.newLabel();
      const bool canBeInside = planewidth >= count;
      if (canBeInside) {
        // inside when 0 <= x + dx <= planewidth - count
        e.ldr(wx, rwptrs, 8 * RWPTR_START_OF_XCOUNTER);
        addConstant(windex, wx, op.dx);
        e.mov_imm(wb1, static_cast<uint32_t>(planewidth - count));
        e.cmp(windex, wb1);
        e.b(a64::HI, edge); // unsigned: negative too
        addConstant(xptr, xptr, op.dx * bytesPerPixel);
        loadAtPointer(r, ln, bytesPerPixel, half);
        convert(op.conv, r, ln);
        e.b(done);
      }
      e.bind(edge);
      gather(op, r, ln, bytesPerPixel, half);
      convert(op.conv, r, ln);
      if (op.bc == borderConstant) { // off screen pixels: the filler, not converted
        e.ldr(wx, rwptrs, 8 * RWPTR_START_OF_XCOUNTER);
        for (int i = 0; i < ln; i++) {
          addConstant(windex, wx, op.dx + 4 * i);
          e.dup4s(vpos, windex);
          e.add4s(vpos, vpos, V{ xRampReg });
          // on screen: min(unsigned position, planewidth - 1) is the position
          e.umin4s(vtmp, vpos, constant(static_cast<uint32_t>(planewidth - 1)));
          e.cmeq4s(vtmp, vtmp, vpos);
          e.bif(V{ r[i] }, constant(floatBits(op.filler)), vtmp);
        }
      }
      e.bind(done);
    }

    if (row && op.bc == borderConstant) { // source row off screen: all filler
      e.add(xtmp, a64::sp, row->slot + 8);
      e.ld1r4s(vtmp, xtmp);
      for (int i = 0; i < ln; i++)
        e.bif(V{ r[i] }, constant(floatBits(op.filler)), vtmp);
    }
  }

  // scale_inputs conversion done by the load itself (borderConstant), as ExprLoadConv::apply
  void convert(const ExprLoadConv& conv, const Item& r, int ln) {
    for (int i = 0; i < ln; i++) {
      const V a{ r[i] };
      if (conv.sub != 0.0f) e.fsub(a, a, constant(floatBits(conv.sub)));
      if (conv.mul != 1.0f) e.fmul(a, a, constant(floatBits(conv.mul)));
      if (conv.add != 0.0f) e.fadd(a, a, constant(floatBits(conv.add)));
      if (conv.add_uv != 0.0f) e.fadd(a, a, constant(floatBits(conv.add_uv)));
    }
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

  // A whole group. With relative loads (dx != 0): one test whether every one of them stays
  // inside the row, then the body without the per load tests and border handling, else the
  // body with them (the body is generated twice).
  void groupBody(int group) {
    // every load reads pixels x + lo .. x + hi - 1: a plain load dx .. dx + group - 1,
    // a hoisted row its whole window
    int lo = 0, hi = 0;
    bool any = false;
    for (const ExprOp& op : ops) {
      if (!isRelativeLoad(op.op))
        continue;
      const HoistedRow* h = findHoisted(op);
      if (!h && op.dx == 0)
        continue;
      const int l = h ? h->lo : op.dx, r = h ? h->lo + 4 * h->nv : op.dx + group;
      lo = any ? std::min(lo, l) : l;
      hi = any ? std::max(hi, r) : r;
      any = true;
    }
    const int minDx = lo;
    // inside when 0 <= x + lo and x + hi <= planewidth
    const long long room = (long long)planewidth - (hi - lo);
    if (!any || room < 0) {
      body(lanes);
      return;
    }
    a64::Emitter::Label edge = e.newLabel(), done = e.newLabel();
    e.ldr(wx, rwptrs, 8 * RWPTR_START_OF_XCOUNTER);
    addConstant(windex, wx, minDx);
    e.mov_imm(wb1, static_cast<uint32_t>(room));
    e.cmp(windex, wb1);
    e.b(a64::HI, edge); // unsigned: negative too
    insideGroup = true;
    body(lanes);
    insideGroup = false;
    e.b(done);
    e.bind(edge);
    body(lanes);
    e.bind(done);
  }

  // the hoisted rows' vectors, converted (the inside-the-row body only)
  void loadHoistedRows() {
    for (const HoistedRow& h : hoisted) {
      if (h.regs.empty())
        continue;
      const int bpp = h.op == opLoadRelSrc8 ? 1 : 2;
      loadPointer(RWPTR_START_OF_INPUTS + h.clip);
      const Row* row = nullptr;
      if (h.dy != 0) {
        for (const Row& c : rows)
          if (c.clip == h.clip && c.dy == h.dy && c.bc == h.bc) row = &c;
        e.ldr(xtmp, a64::sp, row->slot);
        e.add(xptr, xptr, xtmp);
      }
      if (h.lo != 0)
        addConstant(xptr, xptr, h.lo * bpp);
      std::vector<V> R;
      for (int r : h.regs) R.push_back(V{ r });
      // chunks of 16, 8 or 4 bytes through vtmp
      int j = 0;
      while (j < h.nv) {
        const int left = h.nv - j; // vectors still to fill
        const int offset = 4 * j * bpp;
        if (bpp == 1 && left >= 4) {
          e.ldr(a64::Q128, vtmp, xptr, offset);
          e.uxtl2(R[j + 2], vtmp, a64::B8);
          e.uxtl(vtmp, vtmp, a64::B8);
          e.uxtl(R[j], vtmp, a64::H16);
          e.uxtl2(R[j + 1], vtmp, a64::H16);
          e.uxtl2(R[j + 3], R[j + 2], a64::H16);
          e.uxtl(R[j + 2], R[j + 2], a64::H16);
          j += 4;
        }
        else if (left >= 2) {
          e.ldr(bpp == 1 ? a64::D64 : a64::Q128, vtmp, xptr, offset);
          if (bpp == 1)
            e.uxtl(vtmp, vtmp, a64::B8);
          e.uxtl(R[j], vtmp, a64::H16);
          e.uxtl2(R[j + 1], vtmp, a64::H16);
          j += 2;
        }
        else {
          e.ldr(bpp == 1 ? a64::S32 : a64::D64, vtmp, xptr, offset);
          if (bpp == 1)
            e.uxtl(vtmp, vtmp, a64::B8);
          e.uxtl(R[j], vtmp, a64::H16);
          j += 1;
        }
      }
      for (int k = 0; k < h.nv; k++)
        e.ucvtf(R[k], R[k]);
      for (int k = 0; k < h.nv; k++) {
        const V a = R[k];
        if (h.conv.sub != 0.0f) e.fsub(a, a, constant(floatBits(h.conv.sub)));
        if (h.conv.mul != 1.0f) e.fmul(a, a, constant(floatBits(h.conv.mul)));
        if (h.conv.add != 0.0f) e.fadd(a, a, constant(floatBits(h.conv.add)));
        if (h.conv.add_uv != 0.0f) e.fadd(a, a, constant(floatBits(h.conv.add_uv)));
      }
      if (row && h.bc == borderConstant) { // source row off screen: all filler
        e.add(xtmp, a64::sp, row->slot + 8);
        e.ld1r4s(vtmp, xtmp);
        for (int k = 0; k < h.nv; k++)
          e.bif(R[k], constant(floatBits(h.filler)), vtmp);
      }
    }
  }

  // one group of ln lanes at the current pointers
  void body(int ln) {
    if (insideGroup)
      loadHoistedRows();
    for (const ExprOp& op : ops) {
      switch (op.op) {
      case opLoadSrc8:
      case opLoadSrc16:
      case opLoadSrcF32:
      case opLoadSrcF16: {
        const Item r = push(ln);
        loadPointer(RWPTR_START_OF_INPUTS + op.e.ival);
        loadAtPointer(r, ln, op.op == opLoadSrc8 ? 1 : (op.op == opLoadSrc16 || op.op == opLoadSrcF16) ? 2 : 4,
          op.op == opLoadSrcF16);
        break;
      }
      case opLoadRelSrc8:
      case opLoadRelSrc16:
      case opLoadRelSrcF32:
      case opLoadRelSrcF16:
        loadRelative(op, ln);
        break;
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
      case opExp: case opLog: case opSin: case opCos: case opTan:
        for (int i = 0; i < ln; i++) {
          const V a{ stack.back()[i] };
          if (op.op == opExp) expPs(a, 0);
          else if (op.op == opLog) logPs(a, 0);
          else if (op.op == opTan) tanPs(a);
          else sinCosPs(op.op == opSin, a);
        }
        break;
      case opPow: case opAtan2: case opFmod: {
        const Item t1 = pop();         // exponent, x, divisor
        const Item t2 = stack.back();  // base, y, dividend; receives the result
        if (op.op == opPow)
          powLanes(t2, t1, ln);
        else
          for (int i = 0; i < ln; i++) {
            const V a{ t2[i] }, b{ t1[i] };
            if (op.op == opAtan2) atan2Ps(a, b);
            else fmodPs(a, b);
          }
        release(t1, ln);
        break;
      }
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
      case opStoreF16: {
        // fcvtn: round by FPCR.RMode, to nearest even by default, as the C code (float_to_half) and x86 vcvtps2ph
        const Item r = pop();
        loadPointer(RWPTR_START_OF_OUTPUT);
        for (int i = 0; i < ln; i += 2) {
          const bool pair = i + 1 < ln; // 8 halves in one store, else 4
          e.fcvtn(vtmp, V{ r[i] });
          if (pair)
            e.fcvtn2(vtmp, V{ r[i + 1] });
          e.str(pair ? a64::Q128 : a64::D64, vtmp, xptr, 8 * i);
        }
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

  // ---- math functions, ported from ExprEvalAvx2 instruction by instruction, so the
  // results are the same as the x86 AVX2 code gives (also for NaN, infinities and zeros).
  // The only fused operations are where the x86 code uses FMA. Not the C path: that
  // uses the C library, the results agree within rounding for ordinary values.

  V M(int k) const { return V{ mathRegs[k] }; } // scratch register
  void mc(V d, MathConstant c) { e.ldr(a64::Q128, d, xmath, 16 * c); }

  // x86 minps / maxps: x < c ? x : c and x > c ? x : c, c also for a NaN x
  void minps(V x, V c, V mask) { e.fcmgt(mask, c, x); e.bif(x, c, mask); }
  void maxps(V x, V c, V mask) { e.fcmgt(mask, x, c); e.bif(x, c, mask); }

  // acc = acc * x + constant, fused (vfmadd213ps); acc and spare change places
  void horner(V& acc, V& spare, V x, MathConstant c) {
    mc(spare, c);
    e.fmla(spare, acc, x);
    std::swap(acc, spare);
  }

  // scratch: base + 0..4
  void expPs(V x, int base) {
    const V fx = M(base), t = M(base + 1), z = M(base + 2);
    V y = M(base + 3), spare = M(base + 4);
    mc(t, mc_exp_hi);
    minps(x, t, z);
    mc(t, mc_exp_lo);
    maxps(x, t, z);
    mc(t, mc_log2e);
    e.fmul(fx, x, t);
    mc(t, mc_half);
    e.fadd(fx, fx, t);
    // fx = floor(fx)
    e.fcvtzs(t, fx);
    e.scvtf(t, t);
    e.fcmgt(z, t, fx);
    mc(y, mc_one);
    e.and_(z, z, y);
    e.fsub(fx, t, z);
    mc(t, mc_exp_C1);
    e.fmls(x, fx, t);
    mc(t, mc_exp_C2);
    e.fmls(x, fx, t);
    e.fmul(z, x, x);
    mc(y, mc_exp_p0);
    horner(y, spare, x, mc_exp_p1);
    horner(y, spare, x, mc_exp_p2);
    horner(y, spare, x, mc_exp_p3);
    horner(y, spare, x, mc_exp_p4);
    horner(y, spare, x, mc_exp_p5);
    e.mov(spare, x);
    e.fmla(spare, y, z); // y * z + x
    mc(t, mc_one);
    e.fadd(spare, spare, t);
    // times 2^fx
    e.fcvtzs(t, fx);
    mc(z, mc_c7F);
    e.add4s(t, t, z);
    e.shl4s(t, t, 23);
    e.fmul(x, spare, t);
  }

  // scratch: base + 0..5
  void logPs(V x, int base) {
    const V invalid = M(base), ex = M(base + 1), t = M(base + 2), etmp = M(base + 3);
    V y = M(base + 4), spare = M(base + 5);
    e.fcmlt0(invalid, x); // negative: NaN
    mc(t, mc_min_norm_pos);
    maxps(x, t, etmp);
    e.ushr4s(ex, x, 23);
    mc(t, mc_inv_mant_mask);
    e.and_(x, x, t);
    mc(t, mc_half);
    e.orr(x, x, t);
    mc(t, mc_c7F);
    e.sub4s(ex, ex, t);
    e.scvtf(ex, ex);
    mc(t, mc_one);
    e.fadd(ex, ex, t);
    mc(t, mc_sqrthf);
    e.fcmgt(y, t, x);      // x < sqrt(1/2)
    e.and_(etmp, x, y);
    mc(t, mc_one);
    e.fsub(x, x, t);
    e.and_(y, y, t);
    e.fsub(ex, ex, y);
    e.fadd(x, x, etmp);
    const V z = etmp;
    e.fmul(z, x, x);
    mc(y, mc_log_p0);
    horner(y, spare, x, mc_log_p1);
    horner(y, spare, x, mc_log_p2);
    horner(y, spare, x, mc_log_p3);
    horner(y, spare, x, mc_log_p4);
    horner(y, spare, x, mc_log_p5);
    horner(y, spare, x, mc_log_p6);
    horner(y, spare, x, mc_log_p7);
    horner(y, spare, x, mc_log_p8);
    e.fmul(y, y, x);
    e.fmul(y, y, z);
    mc(t, mc_exp_C2); // log q1
    e.fmla(y, ex, t);
    mc(t, mc_half);
    e.fmls(y, z, t);
    e.fadd(x, x, y);
    mc(t, mc_exp_C1); // log q2
    e.fmla(x, ex, t);
    e.orr(x, x, invalid);
  }

  // x = x ^ p. exp(p * log(|x|)), then the sign and the special cases; the x86 code
  // skips these when all x are positive, they change nothing then.
  // Lane by lane in three passes (log, exp, the rest), not the whole pow per lane: the
  // lanes' independent chains overlap then (two lanes on the RPi 5: 1.25x faster).
  // The base of lane i is kept in powSource(i).
  V powSource(int i) const { return i == 0 ? M(0) : M(6 + i); }

  void powLanes(const Item& base, const Item& expo, int ln) {
    for (int i = 0; i < ln; i++) {
      const V x{ base[i] };
      e.mov(powSource(i), x);
      e.fabs(x, x);
      e.zero(M(2));
      maxps(x, M(2), M(1));
      logPs(x, 1);
    }
    for (int i = 0; i < ln; i++) {
      const V x{ base[i] };
      e.fmul(x, x, V{ expo[i] });
      expPs(x, 1);
    }
    for (int i = 0; i < ln; i++)
      powSpecial(V{ base[i] }, V{ expo[i] }, powSource(i));
  }

  // sign and special cases of pow, x = exp(p * log(|src|)) on entry
  void powSpecial(V x, V p, V src) {
    const V neg = M(1), sign = M(2), isint = M(3), mask = M(4);
    // every base positive: the rest changes nothing, skip it (as x86). Four lane masks
    // narrowed to four bytes in a w register.
    const a64::Emitter::Label end = e.newLabel();
    e.fcmgt0(neg, src);
    e.mvn(neg, neg);
    e.xtn(neg, neg, a64::S32);
    e.xtn(neg, neg, a64::H16);
    e.fmov(wtmp, neg);
    e.cbz(wtmp, end);
    e.fcmlt0(neg, src);
    e.fcvtzs(sign, p);
    // fcvtzs saturates, cvttps2dq gives 0x80000000: p >= 2^31 (only then 0x7FFFFFFF) is no
    // integer on x86 (0x7FFFFFFF - -1 wraps to 0x80000000)
    mc(mask, mc_absmask);
    e.cmeq4s(mask, sign, mask);
    e.sub4s(sign, sign, mask);
    e.scvtf(isint, sign);
    e.fcmeq(isint, isint, p);
    e.shl4s(sign, sign, 31);
    e.and_(sign, sign, neg);
    e.and_(sign, sign, isint);
    e.eor(x, x, sign);          // negative base, odd integer exponent
    e.bic(isint, neg, isint);
    e.orr(x, x, isint);         // negative base, fractional exponent: NaN
    e.fabs(mask, p);
    e.fcmgt0(mask, mask);       // p != 0, ordered (a NaN p is false, as _CMP_NEQ_OQ)
    e.fcmeq(neg, src, src);
    e.bic(neg, mask, neg);      // base is NaN and p != 0
    e.orr(x, x, neg);
    e.fcmeq0(neg, src);
    e.fcmgt0(mask, p);
    e.and_(neg, neg, mask);
    e.bic(x, x, neg);           // 0 ^ positive: 0
    e.bind(end);
  }

  void sinCosPs(bool isSin, V x) {
    const V r = M(0), sign = M(1), k = M(2), t = M(3), c = M(4);
    mc(t, mc_absmask);
    if (isSin)
      e.bic(sign, x, t);
    else
      e.zero(sign);
    e.and_(r, x, t);
    mc(c, mc_rintf);
    mc(t, mc_invpi);
    e.fmul(k, r, t);
    e.fadd(k, k, c);
    e.shl4s(t, k, 31);
    e.eor(sign, sign, t);
    e.fsub(k, k, c);
    mc(t, mc_pi1); e.fmls(r, k, t);
    mc(t, mc_pi2); e.fmls(r, k, t);
    mc(t, mc_pi3); e.fmls(r, k, t);
    mc(t, mc_pi4); e.fmls(r, k, t);
    e.fmul(k, r, r);
    if (isSin) {
      V y = t, spare = c;
      mc(y, mc_sinC7);
      mc(spare, mc_sinC9);
      e.fmla(y, k, spare);
      horner(y, spare, k, mc_sinC5);
      horner(y, spare, k, mc_sinC3);
      e.fmul(y, y, k);
      e.fmla(r, r, y);
    }
    else {
      V y = r, spare = t;
      mc(y, mc_cosC6);
      mc(spare, mc_cosC8);
      e.fmla(y, k, spare);
      horner(y, spare, k, mc_cosC4);
      horner(y, spare, k, mc_cosC2);
      horner(y, spare, k, mc_one);
      if (y.n != r.n)
        e.mov(r, y);
    }
    e.eor(x, r, sign);
  }

  void tanPs(V x) {
    const V k = M(0), odd = M(1), r = M(2), z = M(3), t = M(4);
    mc(k, mc_rintf);
    mc(t, mc_tan_2_over_pi);
    e.fmla(k, t, x);        // k * 2/pi + 1.5 * 2^23, fused
    e.shl4s(odd, k, 31);
    e.sshr4s(odd, odd, 31); // all ones in an odd quadrant
    mc(t, mc_rintf);
    e.fsub(k, k, t);
    mc(t, mc_half);
    e.fmul(k, k, t);
    e.mov(r, x);
    mc(t, mc_pi1); e.fmls(r, k, t);
    mc(t, mc_pi2); e.fmls(r, k, t);
    mc(t, mc_pi3); e.fmls(r, k, t);
    mc(t, mc_pi4); e.fmls(r, k, t);
    e.fmul(z, r, r);
    V y = k, spare = t;
    mc(y, mc_tan_c5);
    horner(y, spare, z, mc_tan_c4);
    horner(y, spare, z, mc_tan_c3);
    horner(y, spare, z, mc_tan_c2);
    horner(y, spare, z, mc_tan_c1);
    horner(y, spare, z, mc_tan_c0);
    e.fmul(z, z, r);
    e.mov(spare, r);
    e.fmla(spare, y, z);    // tan(r) = r + r * z * P(z)
    // odd quadrant: -1 / t, even: t / 1
    mc(x, mc_minusone);
    e.bif(x, spare, odd);   // numerator: odd ? -1 : t
    mc(z, mc_one);
    e.bit(z, spare, odd);   // denominator: odd ? t : 1
    e.fdiv(x, x, z);
  }

  // y = atan2(y, x)
  void atan2Ps(V y, V x) {
    const V ax = M(0), ay = M(1), r = M(2), a = M(3), s = M(4), q = M(5), c = M(6), t = M(7), mask = M(8);
    mc(t, mc_absmask);
    e.and_(ax, x, t);
    e.and_(ay, y, t);
    e.mov(a, ax);
    maxps(a, ay, mask);
    e.mov(s, ax);
    minps(s, ay, mask);
    e.fdiv(a, s, a);        // min / max
    e.fmul(s, a, a);
    e.fmul(q, s, s);
    mc(c, mc_atan2_radd);
    mc(t, mc_atan2_rmul);
    e.fmla(c, t, q);
    mc(r, mc_atan2_tadd);
    mc(t, mc_atan2_tmul);
    e.fmla(r, t, q);
    e.fmul(q, s, a);
    e.fmla(r, s, c);
    e.mov(t, a);
    e.fmla(t, r, q);        // r * q + a
    // to the full circle
    mc(r, mc_atan2_halfpi);
    e.fsub(r, r, t);
    e.fcmgt(mask, ay, ax);
    e.bsl(mask, r, t);      // ay > ax ? halfpi - t : t
    mc(r, mc_atan2_pi);
    e.fsub(r, r, mask);
    e.fcmlt0(c, x);
    e.bsl(c, r, mask);      // x < 0 ? pi - v : v
    e.fneg(r, c);
    e.fcmlt0(y, y);
    e.bsl(y, r, c);         // y < 0 ? -v : v
    e.fcmeq(mask, y, y);
    e.and_(y, y, mask);     // (0, 0): NaN to 0
  }

  // r = r - q*D, exact when r/D < 2^24 (fused, single rounding); q is trunc(r/D), maybe one too big: r < 0: r += D
  void fmodRest(V r, V q, V D, V t) {
    e.fmls(r, q, D);
    e.fcmlt0(t, r);
    e.and_(t, t, D);
    e.fadd(r, r, t);
  }

  // wb1 = nonzero when any element of the mask m is set (t: scratch)
  void anySet(V m, V t) {
    e.xtn(t, m, a64::S32);
    e.xtn(t, t, a64::H16);
    e.fmov(wb1, t);
  }

  // x = fmod(x, d), the same as C fmodf (sign of x; NaN for d = 0, x inf or NaN; x for d inf); d is clobbered.
  // As the x86 fmod_ps_avx: exact while |x/d| < 2^24; lanes with a larger quotient (rare) are reduced in a loop by
  // D = |d|*2^k, a multiple of |d| with |r|/D < 2^24: every round is exact, at most 12 rounds.
  void fmodPs(V x, V d) {
    const V ax = M(0), ad = d, q = M(1), r = M(2), t = M(3), t2 = M(4), adp = M(5), e23 = M(6), kf = M(7), Dk = M(8);
    a64::Emitter::Label loop = e.newLabel(), end = e.newLabel();
    mc(t, mc_absmask);
    e.and_(ax, x, t);
    e.and_(ad, d, t);
    e.fdiv(q, ax, ad);
    // large quotient, x finite, d > 0 (NaN fails the compares)
    mc(t2, mc_f2p24);
    e.fcmge(t, q, t2);
    mc(t2, mc_inf);
    e.fcmgt(t2, t2, ax);
    e.and_(t, t, t2);
    e.fcmgt0(t2, ad);
    e.and_(t, t, t2);
    e.frintz(q, q);
    e.orr(r, ax, ax);
    fmodRest(r, q, ad, t2);
    anySet(t, t2);
    e.cbz(wb1, end);
    // only finite d > 0 and finite x take part, the others: r = 0 by d = 1 (the result is set below)
    mc(t2, mc_inf);
    e.fcmgt(t, t2, ax);
    e.fcmgt(q, t2, ad);
    e.and_(t, t, q);
    e.fcmgt0(q, ad);
    e.and_(t, t, q);
    e.and_(r, ax, t);
    mc(adp, mc_one);
    e.bit(adp, ad, t);
    // biased exponent of |d| + 23; a denormal |d| * 2^23 is normal and has it in its exponent field
    e.ushr4s(e23, adp, 23);
    mc(t2, mc_int23);
    e.add4s(e23, e23, t2);
    mc(t2, mc_f2p23);
    e.fmul(t2, adp, t2);
    e.ushr4s(t2, t2, 23);
    mc(q, mc_min_norm_pos);
    e.fcmgt(q, q, adp);
    e.bit(e23, t2, q);
    e.bind(loop);
    // k = exponent(r) - exponent(d) - 23, at least 0: D = |d| * 2^k (three powers of two, k can be up to 277)
    e.ushr4s(kf, r, 23);
    e.sub4s(kf, kf, e23);
    e.scvtf(kf, kf);
    e.fcmgt0(t, kf); // another round needed after this one
    e.zero(q);
    e.fmax(kf, kf, q);
    e.orr(Dk, adp, adp);
    for (int i = 0; i < 3; i++) {
      if (i < 2) {
        mc(t2, mc_f100);
        e.fmin(t2, kf, t2);
        e.fsub(kf, kf, t2);
      }
      else
        e.orr(t2, kf, kf);
      e.fcvtzs(t2, t2);
      mc(q, mc_c7F);
      e.add4s(t2, t2, q);
      e.shl4s(t2, t2, 23);
      e.fmul(Dk, Dk, t2);
    }
    e.fdiv(q, r, Dk);
    e.frintz(q, q);
    fmodRest(r, q, Dk, t2);
    anySet(t, t2);
    e.cbnz(wb1, loop);
    e.bind(end);
    mc(t, mc_signmask);
    e.and_(q, x, t);
    e.orr(q, q, r); // sign of x
    mc(t2, mc_inf);
    e.fcmeq(t, ad, t2);
    e.bit(q, x, t); // d inf: x
    e.fcmgt(t, t2, ax); // x finite
    e.fcmeq(t2, ad, ad); // d not NaN
    e.and_(t, t, t2);
    e.fcmeq0(t2, ad); // d == 0
    e.orr(q, q, t2);
    e.orn(x, q, t); // NaN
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

bool exprGenerateNeon(a64::Emitter& e, const std::vector<ExprOp>& ops, int numInputs, int planewidth, int planeheight, int lanes) {
  return Generator(e, ops, numInputs, planewidth, planeheight, lanes).run();
}
