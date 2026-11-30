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

// A small AArch64 (A64) instruction emitter for the Expr JIT.
//
// Only the instruction forms the generator needs. Every form is one 32 bit word;
// the base opcodes and the field positions are taken from Arm's A64 instruction
// set description (A-profile XML, 2026-09).
//
// Errors (register or immediate out of range, unbound label) do not throw: ok()
// turns false, error() tells the first reason, and the code must not be run.

#ifndef AVS_EXPR_A64EMIT_H
#define AVS_EXPR_A64EMIT_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace a64 {

struct V { int n; };   // SIMD and FP register 0..31; b/h/s/d/q views by instruction
struct X { int n; };   // 64 bit general register; 31: SP or XZR, by instruction
struct W { int n; };   // 32 bit general register; 31: WSP or WZR, by instruction

static constexpr X sp{ 31 };
static constexpr X xzr{ 31 };
static constexpr W wzr{ 31 };

enum Cond { EQ = 0, NE, HS, LO, MI, PL, VS, VC, HI, LS, GE, LT, GT, LE, AL };

// register offset extend (loads and stores)
enum Extend { UXTW = 2, LSL = 3, SXTW = 6 };

enum Shift { SH_LSL = 0, SH_LSR = 1, SH_ASR = 2 };

// element size: also the log2 of its byte count
enum Elem { B8 = 0, H16 = 1, S32 = 2, D64 = 3, Q128 = 4 };

class Emitter {
public:
  struct Label { int id; };

  const std::vector<uint32_t>& code() const { return code_; }
  size_t size() const { return code_.size() * 4; } // bytes
  bool ok() const { return error_ == nullptr; }
  const char* error() const { return error_; }

  // ---- vector floating point, 4 x single -------------------------------
  void fadd(V d, V n, V m) { vvv(0x4E20D400, d, n, m); }
  void fsub(V d, V n, V m) { vvv(0x4EA0D400, d, n, m); }
  void fmul(V d, V n, V m) { vvv(0x6E20DC00, d, n, m); }
  void fdiv(V d, V n, V m) { vvv(0x6E20FC00, d, n, m); }
  void fmax(V d, V n, V m) { vvv(0x4E20F400, d, n, m); }
  void fmin(V d, V n, V m) { vvv(0x4EA0F400, d, n, m); }
  void fmaxnm(V d, V n, V m) { vvv(0x4E20C400, d, n, m); }
  void fminnm(V d, V n, V m) { vvv(0x4EA0C400, d, n, m); }
  void fmla(V d, V n, V m) { vvv(0x4E20CC00, d, n, m); }  // d += n * m, fused
  void fmls(V d, V n, V m) { vvv(0x4EA0CC00, d, n, m); }  // d -= n * m, fused
  void fcmeq(V d, V n, V m) { vvv(0x4E20E400, d, n, m); }
  void fcmge(V d, V n, V m) { vvv(0x6E20E400, d, n, m); }
  void fcmgt(V d, V n, V m) { vvv(0x6EA0E400, d, n, m); }
  void fcmeq0(V d, V n) { vv(0x4EA0D800, d, n); }  // against 0.0
  void fcmgt0(V d, V n) { vv(0x4EA0C800, d, n); }
  void fcmge0(V d, V n) { vv(0x6EA0C800, d, n); }
  void fcmlt0(V d, V n) { vv(0x4EA0E800, d, n); }
  void fcmle0(V d, V n) { vv(0x6EA0D800, d, n); }
  void fabs(V d, V n) { vv(0x4EA0F800, d, n); }
  void fneg(V d, V n) { vv(0x6EA0F800, d, n); }
  void fsqrt(V d, V n) { vv(0x6EA1F800, d, n); }
  void frintn(V d, V n) { vv(0x4E218800, d, n); }  // to nearest, ties to even
  void frintm(V d, V n) { vv(0x4E219800, d, n); }  // floor
  void frintp(V d, V n) { vv(0x4EA18800, d, n); }  // ceil
  void frintz(V d, V n) { vv(0x4EA19800, d, n); }  // truncate
  void frinta(V d, V n) { vv(0x6E218800, d, n); }  // to nearest, ties away

  // ---- conversions ------------------------------------------------------
  void scvtf(V d, V n) { vv(0x4E21D800, d, n); }   // int32 -> float
  void ucvtf(V d, V n) { vv(0x6E21D800, d, n); }   // uint32 -> float
  void fcvtzs(V d, V n) { vv(0x4EA1B800, d, n); }  // float -> int32, truncate, saturate
  void fcvtzu(V d, V n) { vv(0x6EA1B800, d, n); }  // float -> uint32, truncate, saturate
  void fcvtns(V d, V n) { vv(0x4E21A800, d, n); }  // float -> int32, nearest even, saturate
  void fcvtl(V d, V n) { vv(0x0E217800, d, n); }   // 4 x half (low) -> 4 x float
  void fcvtl2(V d, V n) { vv(0x4E217800, d, n); }  // 4 x half (high) -> 4 x float
  void fcvtn(V d, V n) { vv(0x0E216800, d, n); }   // 4 x float -> 4 x half (low)
  void fcvtn2(V d, V n) { vv(0x4E216800, d, n); }  // 4 x float -> 4 x half (high)

  // ---- narrowing; src_elem is H16 (16 -> 8) or S32 (32 -> 16) -----------
  void xtn(V d, V n, Elem src, bool high = false) { narrow(0x0E212800, d, n, src, high); }
  void sqxtn(V d, V n, Elem src, bool high = false) { narrow(0x0E214800, d, n, src, high); }
  void sqxtun(V d, V n, Elem src, bool high = false) { narrow(0x2E212800, d, n, src, high); }
  void uqxtn(V d, V n, Elem src, bool high = false) { narrow(0x2E214800, d, n, src, high); }

  // ---- widening shift; src_elem is B8, H16 or S32; shift 0: uxtl / sxtl -
  void ushll(V d, V n, Elem src, int shift = 0, bool high = false) { widen(0x2F00A400, d, n, src, shift, high); }
  void sshll(V d, V n, Elem src, int shift = 0, bool high = false) { widen(0x0F00A400, d, n, src, shift, high); }
  void uxtl(V d, V n, Elem src) { ushll(d, n, src, 0, false); }
  void uxtl2(V d, V n, Elem src) { ushll(d, n, src, 0, true); }

  // ---- bitwise, 128 bit --------------------------------------------------
  void and_(V d, V n, V m) { vvv(0x4E201C00, d, n, m); }
  void orr(V d, V n, V m) { vvv(0x4EA01C00, d, n, m); }
  void eor(V d, V n, V m) { vvv(0x6E201C00, d, n, m); }
  void bic(V d, V n, V m) { vvv(0x4E601C00, d, n, m); }  // n & ~m
  void orn(V d, V n, V m) { vvv(0x4EE01C00, d, n, m); }  // n | ~m
  void bsl(V d, V n, V m) { vvv(0x6E601C00, d, n, m); }  // d = d ? n : m
  void bit(V d, V n, V m) { vvv(0x6EA01C00, d, n, m); }  // m ? n : d
  void bif(V d, V n, V m) { vvv(0x6EE01C00, d, n, m); }  // m ? d : n
  // bytes n[bytes..15] then m[0..bytes-1]: n:m shifted down by 'bytes' bytes
  void ext(V d, V n, V m, int bytes) { chk(bytes, 0, 15); vvv(0x6E000000 | (uint32_t)bytes << 11, d, n, m); }
  void mov(V d, V n) { orr(d, n, n); }
  void mvn(V d, V n) { vv(0x6E205800, d, n); }

  // ---- vector integer, 4 x int32 -----------------------------------------
  void add4s(V d, V n, V m) { vvv(0x4EA08400, d, n, m); }
  void sub4s(V d, V n, V m) { vvv(0x6EA08400, d, n, m); }
  void smin4s(V d, V n, V m) { vvv(0x4EA06C00, d, n, m); }
  void smax4s(V d, V n, V m) { vvv(0x4EA06400, d, n, m); }
  void umin4s(V d, V n, V m) { vvv(0x6EA06C00, d, n, m); }
  void umax4s(V d, V n, V m) { vvv(0x6EA06400, d, n, m); }
  void cmeq4s(V d, V n, V m) { vvv(0x6EA08C00, d, n, m); }
  void cmgt4s(V d, V n, V m) { vvv(0x4EA03400, d, n, m); }
  void shl4s(V d, V n, int shift) { shiftImm(0x4F005400, d, n, shift, 0, 31, 32 + shift); }
  void sshr4s(V d, V n, int shift) { shiftImm(0x4F000400, d, n, shift, 1, 32, 64 - shift); }
  void ushr4s(V d, V n, int shift) { shiftImm(0x6F000400, d, n, shift, 1, 32, 64 - shift); }

  // ---- element moves -------------------------------------------------------
  void dup4s(V d, V n, int index) { chk(index, 0, 3); vv(0x4E000400 | imm5(S32, index) << 16, d, n); }
  void dup4s(V d, W n) { regs(n.n, 0); vv(0x4E000C00 | imm5(S32, 0) << 16, d, V{ n.n }); }
  void ins(V d, Elem e, int index, W n) { chkElem(e, index); vv(0x4E001C00 | imm5(e, index) << 16, d, V{ n.n }); }
  void ins_s(V d, int dindex, V n, int sindex) {
    chkElem(S32, dindex); chkElem(S32, sindex);
    vv(0x6E000400 | imm5(S32, dindex) << 16 | (uint32_t)(sindex & 3) << 13, d, n);
  }
  void umov(W d, V n, Elem e, int index) { chk(e, B8, S32); chkElem(e, index); vv(0x0E003C00 | imm5(e, index) << 16, V{ d.n }, n); }
  void ext16b(V d, V n, V m, int bytes) { chk(bytes, 0, 15); vvv(0x6E000000 | (uint32_t)(bytes & 15) << 11, d, n, m); }

  // movi / mvni Vd.4s, #imm8, lsl #(0, 8, 16, 24)
  void movi4s(V d, int imm8, int lsl = 0) { moviImm(0x4F000400, d, imm8, lsl); }
  void mvni4s(V d, int imm8, int lsl = 0) { moviImm(0x6F000400, d, imm8, lsl); }
  void zero(V d) { regs(d.n, 0); emit(0x6F00E400 | d.n); }  // movi Vd.2d, #0

  // ---- FP <-> general ---------------------------------------------------------
  void fmov(V d, W n) { regs(d.n, n.n); emit(0x1E270000 | n.n << 5 | d.n); }  // s <- w
  void fmov(W d, V n) { regs(d.n, n.n); emit(0x1E260000 | n.n << 5 | d.n); }  // w <- s

  // ---- vector loads and stores ------------------------------------------------
  // [base, #offset]: offset is a multiple of the access size, 0..4095 * size
  void ldr(Elem size, V t, X base, int offset = 0) { ldstImm(size, true, t, base, offset); }
  void str(Elem size, V t, X base, int offset = 0) { ldstImm(size, false, t, base, offset); }
  // unscaled offset -256..255
  void ldur(Elem size, V t, X base, int offset) { ldstUnscaled(size, true, t, base, offset); }
  void stur(Elem size, V t, X base, int offset) { ldstUnscaled(size, false, t, base, offset); }
  // [base, index{, extend {#log2(size)}}]
  void ldr(Elem size, V t, X base, X index, Extend ext = LSL, bool scaled = false) {
    if (ext != LSL) fail("extend does not fit the index register");
    ldstReg(size, true, t, base, index.n, ext, scaled);
  }
  void str(Elem size, V t, X base, X index, Extend ext = LSL, bool scaled = false) {
    if (ext != LSL) fail("extend does not fit the index register");
    ldstReg(size, false, t, base, index.n, ext, scaled);
  }
  void ldr(Elem size, V t, X base, W index, Extend ext = SXTW, bool scaled = false) {
    if (ext == LSL) fail("extend does not fit the index register");
    ldstReg(size, true, t, base, index.n, ext, scaled);
  }
  void str(Elem size, V t, X base, W index, Extend ext = SXTW, bool scaled = false) {
    if (ext == LSL) fail("extend does not fit the index register");
    ldstReg(size, false, t, base, index.n, ext, scaled);
  }

  // pairs of q registers; offset is a multiple of 16
  void ldp(V t1, V t2, X base, int offset = 0) { pair(0xAD400000, t1.n, t2.n, base, offset, 16); }
  void stp(V t1, V t2, X base, int offset = 0) { pair(0xAD000000, t1.n, t2.n, base, offset, 16); }
  void ldp_post(V t1, V t2, X base, int offset) { pair(0xACC00000, t1.n, t2.n, base, offset, 16); }
  void stp_pre(V t1, V t2, X base, int offset) { pair(0xAD800000, t1.n, t2.n, base, offset, 16); }

  // load one 32 bit value to all four lanes
  void ld1r4s(V t, X base) { regs(t.n, base.n); emit(0x4D40C800 | base.n << 5 | t.n); }
  // load one element into a lane, the other lanes are kept
  void ld1lane(Elem e, V t, int index, X base) {
    chk(e, B8, S32); chkElem(e, index); regs(t.n, base.n);
    const uint32_t pos = (uint32_t)(index & (15 >> e)) << e; // byte position in the register
    const uint32_t opcode = e == B8 ? 0x0D400000 : e == H16 ? 0x0D404000 : 0x0D408000;
    emit(opcode | (pos >> 3 & 1) << 30 | (pos >> 2 & 1) << 12 | (pos & 3) << 10 | base.n << 5 | t.n);
  }

  // ---- general registers ------------------------------------------------------
  void ldr(X t, X base, int offset = 0) { gpImm(0xF9400000, t.n, base, offset, 8); }
  void str(X t, X base, int offset = 0) { gpImm(0xF9000000, t.n, base, offset, 8); }
  void ldr(W t, X base, int offset = 0) { gpImm(0xB9400000, t.n, base, offset, 4); }
  void str(W t, X base, int offset = 0) { gpImm(0xB9000000, t.n, base, offset, 4); }
  void ldp(X t1, X t2, X base, int offset = 0) { pair(0xA9400000, t1.n, t2.n, base, offset, 8); }
  void stp(X t1, X t2, X base, int offset = 0) { pair(0xA9000000, t1.n, t2.n, base, offset, 8); }
  void ldp_post(X t1, X t2, X base, int offset) { pair(0xA8C00000, t1.n, t2.n, base, offset, 8); }
  void stp_pre(X t1, X t2, X base, int offset) { pair(0xA9800000, t1.n, t2.n, base, offset, 8); }

  // immediate 0..4095, or a multiple of 4096 up to 4095 * 4096; register 31 is SP
  void add(X d, X n, int imm) { addSubImm(0x91000000, d.n, n.n, imm); }
  void sub(X d, X n, int imm) { addSubImm(0xD1000000, d.n, n.n, imm); }
  void add(W d, W n, int imm) { addSubImm(0x11000000, d.n, n.n, imm); }
  void sub(W d, W n, int imm) { addSubImm(0x51000000, d.n, n.n, imm); }
  void subs(X d, X n, int imm) { addSubImm(0xF1000000, d.n, n.n, imm); }
  void subs(W d, W n, int imm) { addSubImm(0x71000000, d.n, n.n, imm); }
  void cmp(X n, int imm) { subs(xzr, n, imm); }
  void cmp(W n, int imm) { subs(wzr, n, imm); }

  // shifted register forms; register 31 is XZR / WZR
  void add(X d, X n, X m, Shift s = SH_LSL, int amount = 0) { reg3(0x8B000000, d.n, n.n, m.n, s, amount, 63); }
  void sub(X d, X n, X m, Shift s = SH_LSL, int amount = 0) { reg3(0xCB000000, d.n, n.n, m.n, s, amount, 63); }
  void subs(X d, X n, X m) { reg3(0xEB000000, d.n, n.n, m.n, SH_LSL, 0, 63); }
  void add(W d, W n, W m, Shift s = SH_LSL, int amount = 0) { reg3(0x0B000000, d.n, n.n, m.n, s, amount, 31); }
  void sub(W d, W n, W m, Shift s = SH_LSL, int amount = 0) { reg3(0x4B000000, d.n, n.n, m.n, s, amount, 31); }
  void subs(W d, W n, W m) { reg3(0x6B000000, d.n, n.n, m.n, SH_LSL, 0, 31); }
  void cmp(X n, X m) { subs(xzr, n, m); }
  void cmp(W n, W m) { subs(wzr, n, m); }
  void and_(X d, X n, X m) { reg3(0x8A000000, d.n, n.n, m.n, SH_LSL, 0, 63); }
  void orr(X d, X n, X m) { reg3(0xAA000000, d.n, n.n, m.n, SH_LSL, 0, 63); }
  void eor(X d, X n, X m) { reg3(0xCA000000, d.n, n.n, m.n, SH_LSL, 0, 63); }
  void and_(W d, W n, W m) { reg3(0x0A000000, d.n, n.n, m.n, SH_LSL, 0, 31); }
  void orr(W d, W n, W m) { reg3(0x2A000000, d.n, n.n, m.n, SH_LSL, 0, 31); }
  void eor(W d, W n, W m) { reg3(0x4A000000, d.n, n.n, m.n, SH_LSL, 0, 31); }
  void mov(X d, X m) { orr(d, xzr, m); }  // not for SP: use add(d, sp, 0)
  void mov(W d, W m) { orr(d, wzr, m); }

  void movz(X d, int imm16, int shift = 0) { movWide(0xD2800000, d.n, imm16, shift, 48); }
  void movk(X d, int imm16, int shift = 0) { movWide(0xF2800000, d.n, imm16, shift, 48); }
  void movn(X d, int imm16, int shift = 0) { movWide(0x92800000, d.n, imm16, shift, 48); }
  void movz(W d, int imm16, int shift = 0) { movWide(0x52800000, d.n, imm16, shift, 16); }
  void movk(W d, int imm16, int shift = 0) { movWide(0x72800000, d.n, imm16, shift, 16); }
  void movn(W d, int imm16, int shift = 0) { movWide(0x12800000, d.n, imm16, shift, 16); }
  // any 32 bit constant, one or two instructions
  void mov_imm(W d, uint32_t value) {
    const int lo = (int)(value & 0xFFFF), hi = (int)(value >> 16);
    if (hi == 0) movz(d, lo);
    else if (lo == 0) movz(d, hi, 16);
    else if (hi == 0xFFFF) movn(d, lo ^ 0xFFFF);
    else if (lo == 0xFFFF) movn(d, hi ^ 0xFFFF, 16);
    else { movz(d, lo); movk(d, hi, 16); }
  }

  void madd(X d, X n, X m, X a) { reg4(0x9B000000, d.n, n.n, m.n, a.n); }  // a + n * m
  void msub(X d, X n, X m, X a) { reg4(0x9B008000, d.n, n.n, m.n, a.n); }  // a - n * m
  void madd(W d, W n, W m, W a) { reg4(0x1B000000, d.n, n.n, m.n, a.n); }
  void msub(W d, W n, W m, W a) { reg4(0x1B008000, d.n, n.n, m.n, a.n); }
  void mul(X d, X n, X m) { madd(d, n, m, xzr); }
  void mul(W d, W n, W m) { madd(d, n, m, wzr); }
  void udiv(X d, X n, X m) { reg4(0x9AC00800, d.n, n.n, m.n, 0); }
  void sdiv(X d, X n, X m) { reg4(0x9AC00C00, d.n, n.n, m.n, 0); }
  void udiv(W d, W n, W m) { reg4(0x1AC00800, d.n, n.n, m.n, 0); }
  void sdiv(W d, W n, W m) { reg4(0x1AC00C00, d.n, n.n, m.n, 0); }

  void lsl(X d, X n, int s) { chk(s, 0, 63); bitfield(0xD3400000, d.n, n.n, (64 - s) & 63, 63 - s); }
  void lsr(X d, X n, int s) { chk(s, 0, 63); bitfield(0xD3400000, d.n, n.n, s, 63); }
  void asr(X d, X n, int s) { chk(s, 0, 63); bitfield(0x93400000, d.n, n.n, s, 63); }
  void lsl(W d, W n, int s) { chk(s, 0, 31); bitfield(0x53000000, d.n, n.n, (32 - s) & 31, 31 - s); }
  void lsr(W d, W n, int s) { chk(s, 0, 31); bitfield(0x53000000, d.n, n.n, s, 31); }
  void asr(W d, W n, int s) { chk(s, 0, 31); bitfield(0x13000000, d.n, n.n, s, 31); }
  void sxtw(X d, W n) { bitfield(0x93400000, d.n, n.n, 0, 31); }

  void csel(X d, X n, X m, Cond c) { reg4(0x9A800000 | (uint32_t)c << 12, d.n, n.n, m.n, 0); }
  void csel(W d, W n, W m, Cond c) { reg4(0x1A800000 | (uint32_t)c << 12, d.n, n.n, m.n, 0); }

  // ---- branches ------------------------------------------------------------
  Label newLabel() { labels_.push_back(-1); return Label{ (int)labels_.size() - 1 }; }
  void bind(Label l) {
    if (l.id < 0 || l.id >= (int)labels_.size() || labels_[l.id] >= 0) { fail("label bound twice or unknown"); return; }
    labels_[l.id] = (int)code_.size();
  }
  void b(Label l) { branch(0x14000000, l, false); }
  void b(Cond c, Label l) { branch(0x54000000 | (uint32_t)c, l, true); }
  void cbz(X t, Label l) { regs(t.n, 0); branch(0xB4000000 | t.n, l, true); }
  void cbnz(X t, Label l) { regs(t.n, 0); branch(0xB5000000 | t.n, l, true); }
  void cbz(W t, Label l) { regs(t.n, 0); branch(0x34000000 | t.n, l, true); }
  void cbnz(W t, Label l) { regs(t.n, 0); branch(0x35000000 | t.n, l, true); }
  void ret(X n = X{ 30 }) { regs(n.n, 0); emit(0xD65F0000 | n.n << 5); }

  // Resolves the branches. Call once, after the last instruction; returns ok().
  bool finalize() {
    for (const Fixup& f : fixups_) {
      const int target = (f.label >= 0 && f.label < (int)labels_.size()) ? labels_[f.label] : -1;
      if (target < 0) { fail("branch to unbound label"); continue; }
      const int64_t dist = (int64_t)target - (int64_t)f.at; // in instructions
      const int bits = f.cond19 ? 19 : 26;
      if (dist < -((int64_t)1 << (bits - 1)) || dist >= ((int64_t)1 << (bits - 1))) { fail("branch out of range"); continue; }
      const uint32_t imm = (uint32_t)dist & (((uint32_t)1 << bits) - 1);
      code_[f.at] |= f.cond19 ? imm << 5 : imm;
    }
    fixups_.clear();
    return ok();
  }

private:
  struct Fixup { size_t at; int label; bool cond19; };

  std::vector<uint32_t> code_;
  std::vector<int> labels_;  // instruction index, -1: not bound yet
  std::vector<Fixup> fixups_;
  const char* error_ = nullptr;

  void fail(const char* why) { if (!error_) error_ = why; }
  void emit(uint32_t w) { code_.push_back(w); }
  void chk(int v, int lo, int hi) { if (v < lo || v > hi) fail("immediate out of range"); }
  void chkElem(Elem e, int index) { chk(index, 0, (16 >> e) - 1); }
  void regs(int a, int b, int c = 0, int d = 0) {
    if ((unsigned)a > 31 || (unsigned)b > 31 || (unsigned)c > 31 || (unsigned)d > 31) fail("register out of range");
  }

  void vv(uint32_t op, V d, V n) { regs(d.n, n.n); emit(op | n.n << 5 | d.n); }
  void vvv(uint32_t op, V d, V n, V m) { regs(d.n, n.n, m.n); emit(op | m.n << 16 | n.n << 5 | d.n); }

  static uint32_t imm5(Elem e, int index) { return ((uint32_t)index << (e + 1) | (1u << e)) & 31; }

  void narrow(uint32_t op, V d, V n, Elem src, bool high) {
    chk(src, H16, D64);
    vv(op | (uint32_t)(src - 1) << 22 | (high ? 0x40000000u : 0u), d, n);
  }
  void widen(uint32_t op, V d, V n, Elem src, int shift, bool high) {
    chk(src, B8, S32);
    const int esize = 8 << src;
    chk(shift, 0, esize - 1);
    vv(op | (uint32_t)(esize + shift) << 16 | (high ? 0x40000000u : 0u), d, n);
  }
  void shiftImm(uint32_t op, V d, V n, int shift, int lo, int hi, int immhb) {
    chk(shift, lo, hi);
    vv(op | (uint32_t)(immhb & 0x7F) << 16, d, n);
  }
  void moviImm(uint32_t op, V d, int imm8, int lsl) {
    chk(imm8, 0, 255);
    if (lsl != 0 && lsl != 8 && lsl != 16 && lsl != 24) fail("immediate out of range");
    regs(d.n, 0);
    const uint32_t abc = (uint32_t)(imm8 >> 5) & 7, defgh = (uint32_t)imm8 & 31;
    emit(op | abc << 16 | (uint32_t)(lsl / 8 & 3) << 13 | defgh << 5 | d.n);
  }

  // size and opc fields of the scalar SIMD&FP loads and stores
  static uint32_t ldstSize(Elem size, bool load) {
    const uint32_t sz = size == Q128 ? 0u : (uint32_t)size;
    const uint32_t opc = (size == Q128 ? 2u : 0u) | (load ? 1u : 0u);
    return sz << 30 | opc << 22;
  }
  void ldstImm(Elem size, bool load, V t, X base, int offset) {
    const int bytes = 1 << size;
    if (offset < 0 || offset % bytes != 0 || offset / bytes > 4095) fail("offset out of range");
    regs(t.n, base.n);
    emit(0x3D000000 | ldstSize(size, load) | (uint32_t)(offset / bytes & 4095) << 10 | base.n << 5 | t.n);
  }
  void ldstUnscaled(Elem size, bool load, V t, X base, int offset) {
    chk(offset, -256, 255);
    regs(t.n, base.n);
    emit(0x3C000000 | ldstSize(size, load) | (uint32_t)(offset & 511) << 12 | base.n << 5 | t.n);
  }
  void ldstReg(Elem size, bool load, V t, X base, int index, Extend ext, bool scaled) {
    regs(t.n, base.n, index);
    emit(0x3C200800 | ldstSize(size, load) | (uint32_t)index << 16 | (uint32_t)ext << 13
      | (scaled ? 1u << 12 : 0u) | base.n << 5 | t.n);
  }
  void gpImm(uint32_t op, int t, X base, int offset, int bytes) {
    if (offset < 0 || offset % bytes != 0 || offset / bytes > 4095) fail("offset out of range");
    regs(t, base.n);
    emit(op | (uint32_t)(offset / bytes & 4095) << 10 | base.n << 5 | t);
  }
  void pair(uint32_t op, int t1, int t2, X base, int offset, int bytes) {
    if (offset % bytes != 0 || offset / bytes < -64 || offset / bytes > 63) fail("offset out of range");
    regs(t1, t2, base.n);
    emit(op | (uint32_t)(offset / bytes & 127) << 15 | (uint32_t)t2 << 10 | base.n << 5 | t1);
  }
  void addSubImm(uint32_t op, int d, int n, int imm) {
    uint32_t sh = 0;
    if (imm > 4095 && (imm & 4095) == 0) { imm >>= 12; sh = 1; }
    chk(imm, 0, 4095);
    regs(d, n);
    emit(op | sh << 22 | (uint32_t)(imm & 4095) << 10 | n << 5 | d);
  }
  void reg3(uint32_t op, int d, int n, int m, Shift s, int amount, int maxAmount) {
    chk(amount, 0, maxAmount);
    regs(d, n, m);
    emit(op | (uint32_t)s << 22 | (uint32_t)m << 16 | (uint32_t)(amount & 63) << 10 | n << 5 | d);
  }
  void reg4(uint32_t op, int d, int n, int m, int a) {
    regs(d, n, m, a);
    emit(op | (uint32_t)m << 16 | (uint32_t)a << 10 | n << 5 | d);
  }
  void movWide(uint32_t op, int d, int imm16, int shift, int maxShift) {
    chk(imm16, 0, 0xFFFF);
    if (shift < 0 || shift > maxShift || shift % 16 != 0) fail("immediate out of range");
    regs(d, 0);
    emit(op | (uint32_t)(shift / 16 & 3) << 21 | (uint32_t)(imm16 & 0xFFFF) << 5 | d);
  }
  void bitfield(uint32_t op, int d, int n, int immr, int imms) {
    regs(d, n);
    emit(op | (uint32_t)(immr & 63) << 16 | (uint32_t)(imms & 63) << 10 | n << 5 | d);
  }
  void branch(uint32_t op, Label l, bool cond19) {
    fixups_.push_back({ code_.size(), l.id, cond19 });
    emit(op);
  }
};

} // namespace a64

#endif // AVS_EXPR_A64EMIT_H
