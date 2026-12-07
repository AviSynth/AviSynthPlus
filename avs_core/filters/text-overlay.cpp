// Avisynth v2.5.  Copyright 2002 Ben Rudiak-Gould et al.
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

#include <avs/config.h>
#ifdef AVS_WINDOWS
#include <avs/win.h>
#else
#include <avs/posix.h>
#endif

#include "text-overlay.h"
#include "getalpharect_impl.h"
#include "getalpharect_scalar.h"
#ifdef INTEL_INTRINSICS
#include "intel/text-overlay_sse.h"
#ifdef INTEL_INTRINSICS_AVX512
#include "intel/getalpharect_avx512.h"
#endif
#include "overlay/intel/masked_rowprep_sse41.h"
#include "overlay/intel/masked_rowprep_avx2.h"
#endif
#ifdef NEON_INTRINSICS
#include "overlay/aarch64/masked_rowprep_neon.h"
#endif
#include "../convert/convert_matrix.h"  // for RGB2YUV_Rec601
#include "../convert/convert_helper.h"  // chroma location

#define __STDC_FORMAT_MACROS
#include <inttypes.h>
#include <sstream>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <type_traits>
#include <avs/minmax.h>
#include "../core/internal.h"
#include "../core/info.h"
#include "../core/float16.h"
#include "../core/strings.h"
#include "../core/audio.h"
#include <bitset>

// GetAlphaRect lookup tables, shared by the scalar and all SIMD tiers (declared in getalpharect_impl.h).
const GARTables& gar_tables() noexcept {
  static const GARTables t = []() {
    GARTables t{};
    const double scale = 516.0 * 64.0 / std::sqrt(128.0);
    for (int i = 0; i <= 128; i++)
      t.gamma[i] = (uint16_t)(std::sqrt((double)i) * scale + 0.5);
    for (int i = 0; i < 256; i++) {
      uint8_t b = 0, l = 0, r = 0;
      if (i &   1) { b=1; l|=0x01; r|=0xFF; }
      if (i &   2) { ++b; l|=0x03; r|=0xFE; }
      if (i &   4) { ++b; l|=0x07; r|=0xFC; }
      if (i &   8) { ++b; l|=0x0F; r|=0xF8; }
      if (i &  16) { ++b; l|=0x1F; r|=0xF0; }
      if (i &  32) { ++b; l|=0x3F; r|=0xE0; }
      if (i &  64) { ++b; l|=0x7F; r|=0xC0; }
      if (i & 128) { ++b; l|=0xFF; r|=0x80; }
      t.bitcnt[i] = b; t.bitexl[i] = l; t.bitexr[i] = r;
    }
    return t;
  }();
  return t;
}

#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
static HFONT LoadFont(const char name[], int size, bool bold, bool italic, int width=0, int angle=0)
{
  return CreateFont( size, width, angle, angle, bold ? FW_BOLD : FW_NORMAL,
                     italic, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                     CLIP_DEFAULT_PRECIS, DEFAULT_QUALITY, FF_DONTCARE | FIXED_PITCH /*FF_DONTCARE | DEFAULT_PITCH*/, name );
  // avs+: force fixed pitch when font is not found by name
}
#endif

/********************************************************************
***** Declare index of new filters for Avisynth's filter engine *****
********************************************************************/

extern const AVSFunction Text_filters[] = {
  { "ShowFrameNumber",BUILTIN_FUNC_PREFIX,
  "c[scroll]b[offset]i[x]f[y]f[font]s[size]f[text_color]i[halo_color]i[font_width]f[font_angle]f[bold]b[italic]b[noaa]b[gdi]b",
  ShowFrameNumber::Create },

  { "ShowCRC32",BUILTIN_FUNC_PREFIX,
  "c[scroll]b[offset]i[x]f[y]f[font]s[size]f[text_color]i[halo_color]i[font_width]f[font_angle]f[bold]b[italic]b[noaa]b[channels]s[mode]i[showmode]i[gdi]b",
  ShowCRC32::Create },

  { "ShowSMPTE",BUILTIN_FUNC_PREFIX,
  "c[fps]f[offset]s[offset_f]i[x]f[y]f[font]s[size]f[text_color]i[halo_color]i[font_width]f[font_angle]f[bold]b[italic]b[noaa]b[gdi]b",
  ShowSMPTE::CreateSMTPE },
    
  { "ShowTime",BUILTIN_FUNC_PREFIX,
  "c[offset_f]i[x]f[y]f[font]s[size]f[text_color]i[halo_color]i[font_width]f[font_angle]f[bold]b[italic]b[noaa]b[gdi]b",
  ShowSMPTE::CreateTime },

  { "Info", BUILTIN_FUNC_PREFIX, "c[font]s[size]f[text_color]i[halo_color]i[bold]b[italic]b[noaa]b[cpu]b[x]f[y]f[align]i[gdi]b", FilterInfo::Create },  // clip

  { "Subtitle",BUILTIN_FUNC_PREFIX,
  "cs[x]f[y]f[first_frame]i[last_frame]i[font]s[size]f[text_color]i[halo_color]i"
  "[align]i[spc]i[lsp]i[font_width]f[font_angle]f[interlaced]b[font_filename]s[utf8]b[bold]b[italic]b[noaa]b[placement]s[gdi]b",
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
    Subtitle::Create
#else
    SimpleText::Create // poor man's SubTitle, it's simulated with SimpleText
#endif
  },       // see docs!

  { "Compare",BUILTIN_FUNC_PREFIX,
  "cc[channels]s[logfile]s[show_graph]b[gdi]b[utf8]b",
  Compare::Create },

  { "Text",BUILTIN_FUNC_PREFIX,
  "cs[x]f[y]f[first_frame]i[last_frame]i[font]s[size]f[text_color]i[halo_color]i"
  "[align]i[spc]i[lsp]i[font_width]f[font_angle]f[interlaced]b[font_filename]s[utf8]b[bold]b[italic]b[noaa]b[placement]s[gdi]b",
    SimpleText::Create },

  { 0 }
};





#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
/******************************
 *******   Anti-alias    ******
 *****************************/

// Select the best rowprep function for soa_mask_mode (SoA = Structure of Arrays,
// the row-interleaved layout used by soa_buf/ApplyPlanar_SoA below) at construction time.
using rowprep_u16_fn_t = const uint16_t*(*)(const uint16_t*, int, int, int, int, uint16_t*, int, int, MagicDiv);

static rowprep_u16_fn_t select_rowprep_u16(MaskMode mode, int64_t cpuFlags)
{
#ifdef INTEL_INTRINSICS
  if (cpuFlags & CPUF_AVX2) {
    switch (mode) {
    case MASK444:         return prepare_effective_mask_for_row_avx2<MASK444,         uint16_t, true>;
    case MASK411:         return prepare_effective_mask_for_row_avx2<MASK411,         uint16_t, true>;
    case MASK411_TOPLEFT: return prepare_effective_mask_for_row_avx2<MASK411_TOPLEFT, uint16_t, true>;
    case MASK420:         return prepare_effective_mask_for_row_avx2<MASK420,         uint16_t, true>;
    case MASK420_MPEG2:   return prepare_effective_mask_for_row_avx2<MASK420_MPEG2,   uint16_t, true>;
    case MASK420_TOPLEFT: return prepare_effective_mask_for_row_avx2<MASK420_TOPLEFT, uint16_t, true>;
    case MASK422:         return prepare_effective_mask_for_row_avx2<MASK422,         uint16_t, true>;
    case MASK422_MPEG2:   return prepare_effective_mask_for_row_avx2<MASK422_MPEG2,   uint16_t, true>;
    case MASK440:         return prepare_effective_mask_for_row_avx2<MASK440,         uint16_t, true>;
    case MASK440_TOPLEFT: return prepare_effective_mask_for_row_avx2<MASK440_TOPLEFT, uint16_t, true>;
    case MASK410:         return prepare_effective_mask_for_row_avx2<MASK410,         uint16_t, true>;
    case MASK410_TOPLEFT: return prepare_effective_mask_for_row_avx2<MASK410_TOPLEFT, uint16_t, true>;
    case MASK410_MPEG2  : return prepare_effective_mask_for_row_avx2<MASK410_MPEG2  , uint16_t, true>;
    default: break;
    }
  }
  if (cpuFlags & CPUF_SSE4_1) {
    switch (mode) {
    case MASK444:         return prepare_effective_mask_for_row_sse41<MASK444,         uint16_t, true>;
    case MASK411:         return prepare_effective_mask_for_row_sse41<MASK411,         uint16_t, true>;
    case MASK411_TOPLEFT: return prepare_effective_mask_for_row_sse41<MASK411_TOPLEFT, uint16_t, true>;
    case MASK420:         return prepare_effective_mask_for_row_sse41<MASK420,         uint16_t, true>;
    case MASK420_MPEG2:   return prepare_effective_mask_for_row_sse41<MASK420_MPEG2,   uint16_t, true>;
    case MASK420_TOPLEFT: return prepare_effective_mask_for_row_sse41<MASK420_TOPLEFT, uint16_t, true>;
    case MASK422:         return prepare_effective_mask_for_row_sse41<MASK422,         uint16_t, true>;
    case MASK422_MPEG2:   return prepare_effective_mask_for_row_sse41<MASK422_MPEG2,   uint16_t, true>;
    case MASK440:         return prepare_effective_mask_for_row_sse41<MASK440,         uint16_t, true>;
    case MASK440_TOPLEFT: return prepare_effective_mask_for_row_sse41<MASK440_TOPLEFT, uint16_t, true>;
    case MASK410:         return prepare_effective_mask_for_row_sse41<MASK410,         uint16_t, true>;
    case MASK410_TOPLEFT: return prepare_effective_mask_for_row_sse41<MASK410_TOPLEFT, uint16_t, true>;
    case MASK410_MPEG2  : return prepare_effective_mask_for_row_sse41<MASK410_MPEG2  , uint16_t, true>;
    default: break;
    }
  }
#elif defined(NEON_INTRINSICS)
  if (cpuFlags & CPUF_ARM_NEON) {
    switch (mode) {
    case MASK444:         return prepare_effective_mask_for_row_neon<MASK444,         uint16_t, true>;
    case MASK411:         return prepare_effective_mask_for_row_neon<MASK411,         uint16_t, true>;
    case MASK411_TOPLEFT: return prepare_effective_mask_for_row_neon<MASK411_TOPLEFT, uint16_t, true>;
    case MASK420:         return prepare_effective_mask_for_row_neon<MASK420,         uint16_t, true>;
    case MASK420_MPEG2:   return prepare_effective_mask_for_row_neon<MASK420_MPEG2,   uint16_t, true>;
    case MASK420_TOPLEFT: return prepare_effective_mask_for_row_neon<MASK420_TOPLEFT, uint16_t, true>;
    case MASK422:         return prepare_effective_mask_for_row_neon<MASK422,         uint16_t, true>;
    case MASK422_MPEG2:   return prepare_effective_mask_for_row_neon<MASK422_MPEG2,   uint16_t, true>;
    case MASK440:         return prepare_effective_mask_for_row_neon<MASK440,         uint16_t, true>;
    case MASK440_TOPLEFT: return prepare_effective_mask_for_row_neon<MASK440_TOPLEFT, uint16_t, true>;
    case MASK410:         return prepare_effective_mask_for_row_neon<MASK410,         uint16_t, true>;
    case MASK410_TOPLEFT: return prepare_effective_mask_for_row_neon<MASK410_TOPLEFT, uint16_t, true>;
    case MASK410_MPEG2  : return prepare_effective_mask_for_row_neon<MASK410_MPEG2  , uint16_t, true>;
    default: break;
    }
  }
#else
  (void)cpuFlags;
#endif
  switch (mode) {
  case MASK444:         return prepare_effective_mask_for_row<MASK444,         uint16_t, true>;
  case MASK411:         return prepare_effective_mask_for_row<MASK411,         uint16_t, true>;
  case MASK411_TOPLEFT: return prepare_effective_mask_for_row<MASK411_TOPLEFT, uint16_t, true>;
  case MASK420:         return prepare_effective_mask_for_row<MASK420,         uint16_t, true>;
  case MASK420_MPEG2:   return prepare_effective_mask_for_row<MASK420_MPEG2,   uint16_t, true>;
  case MASK420_TOPLEFT: return prepare_effective_mask_for_row<MASK420_TOPLEFT, uint16_t, true>;
  case MASK422:         return prepare_effective_mask_for_row<MASK422,         uint16_t, true>;
  case MASK422_MPEG2:   return prepare_effective_mask_for_row<MASK422_MPEG2,   uint16_t, true>;
  case MASK440:         return prepare_effective_mask_for_row<MASK440,         uint16_t, true>;
  case MASK440_TOPLEFT: return prepare_effective_mask_for_row<MASK440_TOPLEFT, uint16_t, true>;
  case MASK410:         return prepare_effective_mask_for_row<MASK410,         uint16_t, true>;
  case MASK410_TOPLEFT: return prepare_effective_mask_for_row<MASK410_TOPLEFT, uint16_t, true>;
  case MASK410_MPEG2  : return prepare_effective_mask_for_row<MASK410_MPEG2  , uint16_t, true>;
  default: break;
  }
  return nullptr;
}

Antialiaser::Antialiaser(int width, int height, const char fontname[], int size,
  int _textcolor, int _halocolor, bool _bold, bool _italic, bool _noaa,
  int64_t cpuFlags,
  int _chromaplacement,
  int font_width, int font_angle, bool _interlaced) :
  soa_buf(nullptr), w_stride(0),
  chromaplacement(_chromaplacement),
  w(width), h(height), textcolor(_textcolor), halocolor(_halocolor),
  alpha_gen(0), uv_prep_gen(0), uv_prep_mode(-1), uv_prep_uvw(0), uv_prep_x0(0), uv_prep_cw(0),
  uv_prep_y0(0), uv_prep_y1(-1), uv_prep_ystep(1),
  dirty(true), interlaced(_interlaced),
  bold(_bold), italic(_italic), noaa(_noaa)
{
  // row preparation functions convert a luma mask to chroma masks with correct chroma placement
  // for subsampled formats.
  // Pre-select SIMD rowprep for every MaskMode (411, 420 and 422 variants, 444, 440, 410)
  for (int m = 0; m < MASK_MODE_COUNT; ++m)
    rowprep_fns[m] = select_rowprep_u16(static_cast<MaskMode>(m), cpuFlags);

#ifdef INTEL_INTRINSICS
  // Select best GetAlphaRect implementation (noaa and interlaced baked in via template)
  getalpharect_fn = nullptr;
#ifdef INTEL_INTRINSICS_AVX512
  if (cpuFlags & CPUF_AVX512_FAST)
    getalpharect_fn = GetAlphaRect_select_avx512(_noaa, _interlaced);
#endif
  if (!getalpharect_fn && (cpuFlags & CPUF_AVX2))
    getalpharect_fn = GetAlphaRect_select_avx2(_noaa, _interlaced);
  if (!getalpharect_fn && (cpuFlags & CPUF_SSE4_1))
    getalpharect_fn = GetAlphaRect_select_sse41(_noaa, _interlaced);
  // nullptr means scalar fallback (called directly inside GetAlphaRect())
#elif defined(NEON_INTRINSICS)
  getalpharect_fn = (cpuFlags & CPUF_ARM_NEON) ? GetAlphaRect_select_neon(_noaa, _interlaced) : nullptr;
#endif

  struct {
    BITMAPINFOHEADER bih;
    RGBQUAD clr[2];
  } b;

  b.bih.biSize                    = sizeof(BITMAPINFOHEADER);
  b.bih.biWidth                   = width * 8 + 32;
  b.bih.biHeight                  = height * 8 + 32;
  b.bih.biBitCount                = 1;
  b.bih.biPlanes                  = 1;
  b.bih.biCompression             = BI_RGB;
  b.bih.biXPelsPerMeter   = 0;
  b.bih.biYPelsPerMeter   = 0;
  b.bih.biClrUsed                 = 2;
  b.bih.biClrImportant    = 2;
  b.clr[0].rgbBlue = b.clr[0].rgbGreen = b.clr[0].rgbRed = 0;
  b.clr[1].rgbBlue = b.clr[1].rgbGreen = b.clr[1].rgbRed = 255;

  hdcAntialias = CreateCompatibleDC(NULL);
  if (hdcAntialias) {
  hbmAntialias = CreateDIBSection
    ( hdcAntialias,
    (BITMAPINFO *)&b,
    DIB_RGB_COLORS,
    &lpAntialiasBits,
    NULL,
    0 );
  if (hbmAntialias) {
    hbmDefault = (HBITMAP)SelectObject(hdcAntialias, hbmAntialias);
    HFONT newfont = LoadFont(fontname, size, bold, italic, font_width, font_angle);
    hfontDefault = newfont ? (HFONT)SelectObject(hdcAntialias, newfont) : 0;

    SetMapMode(hdcAntialias, MM_TEXT);
    SetTextColor(hdcAntialias, 0xffffff);
    SetBkColor(hdcAntialias, 0);

    // 64 byte boundary of the four planes for row-interleaved SoA
    // One single buffer allocation for multiple planes,
    w_stride = (width + 31) & ~31;
    soa_buf = new(std::nothrow) uint16_t[w_stride * height * 4];
    if (!soa_buf) {
      FreeDC();
    } else {
      uv_buf_ba.resize(width);
      uv_buf_u.resize(width);
      uv_buf_v.resize(width);
    }
  }
  }
}


Antialiaser::~Antialiaser() {
  FreeDC();
  delete[] soa_buf;
}


HDC Antialiaser::GetDC() {
  dirty = true;
  return hdcAntialias;
}


void Antialiaser::FreeDC() {
  if (hdcAntialias) { // :FIXME: Interlocked
    if (hbmDefault) {
    DeleteObject(SelectObject(hdcAntialias, hbmDefault));
    hbmDefault = 0;
  }
    if (hfontDefault) {
    DeleteObject(SelectObject(hdcAntialias, hfontDefault));
    hfontDefault = 0;
  }
    DeleteDC(hdcAntialias);
    hdcAntialias = 0;
  }
}


// 16 bit float in ApplyPlanar_SoA: the 32 bit float formulas on the widened sample, rounded once
static constexpr int text_bpp_half = 0;

void Antialiaser::Apply(const VideoInfo& vi, PVideoFrame* frame, int pitch)
{
  if (!soa_buf) return;

  if (vi.IsRGB32())
    ApplyRGB_packed<uint8_t, true>((*frame)->GetWritePtr(), pitch);
  else if (vi.IsRGB64())
    ApplyRGB_packed<uint16_t, true>((*frame)->GetWritePtr(), pitch);
  else if (vi.IsRGB24())
    ApplyRGB_packed<uint8_t, false>((*frame)->GetWritePtr(), pitch);
  else if (vi.IsRGB48())
    ApplyRGB_packed<uint16_t, false>((*frame)->GetWritePtr(), pitch);
  else if (vi.IsYUY2()) {
    // YUY2 is 4:2:2: same chroma placement handling as planar 4:2:2 (YV16)
    ApplyYUY2((*frame)->GetWritePtr(), pitch, resolveChromaMaskMode(chromaLocationToMaskPlacement(chromaplacement, vi), vi));
  }
  else if (vi.IsPlanar()) {
    const bool isRGB = vi.IsPlanarRGB() || vi.IsPlanarRGBA();
    BYTE* bufY  = isRGB ? (*frame)->GetWritePtr(PLANAR_R) : (*frame)->GetWritePtr();
    BYTE* bufU  = nullptr;
    BYTE* bufV  = nullptr;
    int pitchUV = 0;
    if (vi.NumComponents() > 1 && !vi.IsYA()) {
      pitchUV = isRGB ? (*frame)->GetPitch(PLANAR_G) : (*frame)->GetPitch(PLANAR_U);
      bufU    = isRGB ? (*frame)->GetWritePtr(PLANAR_G) : (*frame)->GetWritePtr(PLANAR_U);
      bufV    = isRGB ? (*frame)->GetWritePtr(PLANAR_B) : (*frame)->GetWritePtr(PLANAR_V);
    }
    const int bpp = vi.IsFloat16() ? text_bpp_half : vi.BitsPerComponent();
#define CALL_SOA(mode) \
    switch (bpp) { \
    case text_bpp_half: ApplyPlanar_SoA<mode, text_bpp_half>(bufY, pitch, pitchUV, bufU, bufV, isRGB); break; \
    case 8:  ApplyPlanar_SoA<mode,  8>(bufY, pitch, pitchUV, bufU, bufV, isRGB); break; \
    case 10: ApplyPlanar_SoA<mode, 10>(bufY, pitch, pitchUV, bufU, bufV, isRGB); break; \
    case 12: ApplyPlanar_SoA<mode, 12>(bufY, pitch, pitchUV, bufU, bufV, isRGB); break; \
    case 14: ApplyPlanar_SoA<mode, 14>(bufY, pitch, pitchUV, bufU, bufV, isRGB); break; \
    case 16: ApplyPlanar_SoA<mode, 16>(bufY, pitch, pitchUV, bufU, bufV, isRGB); break; \
    case 32: ApplyPlanar_SoA<mode, 32>(bufY, pitch, pitchUV, bufU, bufV, isRGB); break; \
    }
    // Compute MaskMode from clip format (Is411()/Is420()/... + stored chromaplacement)
    // via the shared resolver (blend_common.h), which also drives Overlay/Layer.
    MaskMode mode = MASK444;
    if ((vi.IsYUV() || vi.IsYUVA()) && !vi.IsY() && !vi.IsYA()) {
      if (!vi.Is444() && !vi.Is411() && !vi.Is440() && !vi.Is410() && !vi.Is420() && !vi.Is422())
        throw AvisynthError("Antialiaser::Apply: unsupported chroma subsampling for text overlay");
      // chromaplacement (ChromaLocation_e) mapped to the nearest implemented mask kernel,
      // same as Overlay/Layer
      mode = resolveChromaMaskMode(chromaLocationToMaskPlacement(chromaplacement, vi), vi);
    }
    switch (mode) {
    case MASK444:         CALL_SOA(MASK444);         break;
    case MASK411:         CALL_SOA(MASK411);         break;
    case MASK411_TOPLEFT: CALL_SOA(MASK411_TOPLEFT); break;
    case MASK440:         CALL_SOA(MASK440);         break;
    case MASK440_TOPLEFT: CALL_SOA(MASK440_TOPLEFT); break;
    case MASK410:         CALL_SOA(MASK410);         break;
    case MASK410_TOPLEFT: CALL_SOA(MASK410_TOPLEFT); break;
    case MASK410_MPEG2  : CALL_SOA(MASK410_MPEG2  ); break;
    case MASK420:         CALL_SOA(MASK420);         break;
    case MASK420_MPEG2:   CALL_SOA(MASK420_MPEG2);   break;
    case MASK420_TOPLEFT: CALL_SOA(MASK420_TOPLEFT); break;
    case MASK422:         CALL_SOA(MASK422);         break;
    case MASK422_MPEG2:   CALL_SOA(MASK422_MPEG2);   break;
    case MASK_MODE_COUNT: break;
    }
#undef CALL_SOA
  }
}

// The GetAlphaRect colour addends are 8 bit level * coverage * 256.99 (33024 * 255 / 32768 at full coverage).
// The 8 bit blend's >>8 needs this scale, and it is 257 for full range RGB at higher bit depths as well.
// Limited range YUV is a plain shift: back to level * coverage * 256. Ratio 32768 / 32895. The addend is truncated,
// rounding up makes all 256 levels exact at full coverage.
static AVS_FORCEINLINE int text_addend_to_limited(int addend) {
  return (int)((addend * (int64_t)16712443 + 16760439) >> 24);
}

// Float: addends to 8 bit level / 255 at full coverage. 33024 * 255 * 255 / 32768
static constexpr float text_addend_to_float = 1.0f / 65533.0078125f;

// 32 bit float or 16 bit float (half) samples, read and written as float
template<int bits_per_pixel>
struct TextFloatSample {
  static AVS_FORCEINLINE float load(const BYTE* row, int x) {
    if constexpr (bits_per_pixel == text_bpp_half) return half_to_float(reinterpret_cast<const uint16_t*>(row)[x]);
    else return reinterpret_cast<const float*>(row)[x];
  }
  static AVS_FORCEINLINE void store(BYTE* row, int x, float v) {
    if constexpr (bits_per_pixel == text_bpp_half) reinterpret_cast<uint16_t*>(row)[x] = float_to_half(v);
    else reinterpret_cast<float*>(row)[x] = v;
  }
};

// Hoping that bits_per_pixel template make it quicker
template<MaskMode maskMode, int bits_per_pixel>
void Antialiaser::ApplyPlanar_SoA(BYTE* buf, int pitch, int pitchUV, BYTE* bufU, BYTE* bufV, bool isRGB)
{
  constexpr int stepX = MaskHSubsample<maskMode>;
  constexpr int stepY = MaskVSubsample<maskMode>;
  constexpr int shiftX = stepX == 4 ? 2 : stepX == 2 ? 1 : 0;
  constexpr int shiftY = stepY == 4 ? 2 : stepY == 2 ? 1 : 0;

  if (dirty) {
    GetAlphaRect();
    xl &= -stepX; xr |= stepX - 1;
    yb &= -stepY; yt |= stepY - 1;
  }
  // The abbreviation 'ba' stands for basealpha.


  // === Y/R plane — row-interleaved SoA: plane 0=ba (basealpha), 1=ry ===
  const uint16_t* y_row_ptr = soa_buf + yb * 4 * w_stride;
  BYTE* buf_row = buf + pitch * yb;

  if constexpr (bits_per_pixel == 8) {
    for (int y = yb; y <= yt; ++y) {
      const uint16_t* ba_y = y_row_ptr;
      const uint16_t* ry_y = y_row_ptr + w_stride;
      for (int x = xl; x <= xr; ++x) {
        const int ba = ba_y[x];
        if (ba != 256)
          buf_row[x] = BYTE((buf_row[x] * ba + ry_y[x]) >> 8);
      }
      buf_row   += pitch;
      y_row_ptr += 4 * w_stride;
    }
  } else if constexpr (bits_per_pixel >= 10 && bits_per_pixel <= 16) {
    for (int y = yb; y <= yt; ++y) {
      const uint16_t* ba_y = y_row_ptr;
      const uint16_t* ry_y = y_row_ptr + w_stride;
      uint16_t* p = reinterpret_cast<uint16_t*>(buf_row);
      for (int x = xl; x <= xr; ++x) {
        const int ba = ba_y[x];
        if (ba != 256) {
          const int addend = isRGB ? ry_y[x] << (bits_per_pixel - 8) : (text_addend_to_limited(ry_y[x]) << (bits_per_pixel - 8)) + 128;
          // ba + addend's weight can be slightly above 256
          p[x] = (uint16_t)std::min((p[x] * ba + addend) >> 8, (1 << bits_per_pixel) - 1);
        }
      }
      buf_row   += pitch;
      y_row_ptr += 4 * w_stride;
    }
  } else { // float (32 or 16 bit): Y/R plane assumes 0..1 scale
    using S = TextFloatSample<bits_per_pixel>;
    for (int y = yb; y <= yt; ++y) {
      const uint16_t* ba_y = y_row_ptr;
      const uint16_t* ry_y = y_row_ptr + w_stride;
      for (int x = xl; x <= xr; ++x) {
        const int ba = ba_y[x];
        if (ba != 256)
          S::store(buf_row, x, S::load(buf_row, x) * ba / 256.0f + ry_y[x] * text_addend_to_float);
      }
      buf_row   += pitch;
      y_row_ptr += 4 * w_stride;
    }
  }

  if (!bufU) return;

  // === U/G and V/B planes — plane 2=u, 3=v; chroma-placement-aware downsampling ===
  const int uv_width = w >> shiftX;
  // One chroma block of margin around the dirty rectangle: the chroma mask filters reach into the
  // neighbouring blocks (see MaskMode in blend_common.h), so text at the rectangle's edge also changes
  // the chroma just outside it. Clamped to the plane; rows: first luma rows of the chroma rows.
  const int xl_uv    = std::max((xl >> shiftX) - 1, 0);
  const int xr_uv    = std::min((xr >> shiftX) + 1, uv_width - 1);
  const int yb_uv    = std::max(yb - stepY, 0);
  const int yt_uv    = std::min(yt + stepY, h - 1);
  // Chroma rows of the mask (alpha, U, V), downsampled to UV width with the chroma placement kernel:
  // prepared once per bitmap and mask mode, see PrepareChroma. Row r: [ba|u|v], index xs - xl_uv.
  const int cw = xr_uv - xl_uv + 1;
  if (cw <= 0 || yt_uv < yb_uv) return;
  const uint16_t* prep_row = PrepareChroma(maskMode, uv_width, xl_uv, xr_uv, yb_uv, yt_uv, stepY);
  BYTE* bufU_row = bufU + pitchUV * (yb_uv >> shiftY);
  BYTE* bufV_row = bufV + pitchUV * (yb_uv >> shiftY);

  // +1 * w_stride was already handled: Y
  if constexpr (bits_per_pixel == 8) {
    for (int y = yb_uv; y <= yt_uv; y += stepY) {
      const uint16_t* ba_row = prep_row;
      const uint16_t* u_row  = prep_row + cw;
      const uint16_t* v_row  = prep_row + 2 * cw;
      for (int xs = xl_uv; xs <= xr_uv; ++xs) {
        const int ba = ba_row[xs - xl_uv];
        if (ba != 256) {
          bufU_row[xs] = BYTE((bufU_row[xs] * ba + u_row[xs - xl_uv]) >> 8);
          bufV_row[xs] = BYTE((bufV_row[xs] * ba + v_row[xs - xl_uv]) >> 8);
        }
      }
      bufU_row   += pitchUV;
      bufV_row   += pitchUV;
      prep_row   += 3 * cw;
    }
  } else if constexpr (bits_per_pixel >= 10 && bits_per_pixel <= 16) {
    for (int y = yb_uv; y <= yt_uv; y += stepY) {
      const uint16_t* ba_row = prep_row;
      const uint16_t* u_row  = prep_row + cw;
      const uint16_t* v_row  = prep_row + 2 * cw;
      uint16_t* pU = reinterpret_cast<uint16_t*>(bufU_row);
      uint16_t* pV = reinterpret_cast<uint16_t*>(bufV_row);
      for (int xs = xl_uv; xs <= xr_uv; ++xs) {
        const int ba = ba_row[xs - xl_uv];
        if (ba != 256) {
          const int addend_u = isRGB ? u_row[xs - xl_uv] << (bits_per_pixel - 8) : (text_addend_to_limited(u_row[xs - xl_uv]) << (bits_per_pixel - 8)) + 128;
          const int addend_v = isRGB ? v_row[xs - xl_uv] << (bits_per_pixel - 8) : (text_addend_to_limited(v_row[xs - xl_uv]) << (bits_per_pixel - 8)) + 128;
          pU[xs] = (uint16_t)std::min((pU[xs] * ba + addend_u) >> 8, (1 << bits_per_pixel) - 1);
          pV[xs] = (uint16_t)std::min((pV[xs] * ba + addend_v) >> 8, (1 << bits_per_pixel) - 1);
        }
      }
      bufU_row   += pitchUV;
      bufV_row   += pitchUV;
      prep_row   += 3 * cw;
    }
  } else { // float UV
    // 32-bit float UV neutral chroma is 0.0f
    const float middle_shift = isRGB ? 0.0f : -uv8tof(0); // 128/255, the addends are not signed. Correction needed in and out
    constexpr float scale_1_per_256 = 1.0f / 256.0f;
    for (int y = yb_uv; y <= yt_uv; y += stepY) {
      const uint16_t* ba_row = prep_row;
      const uint16_t* u_row  = prep_row + cw;
      const uint16_t* v_row  = prep_row + 2 * cw;
      using S = TextFloatSample<bits_per_pixel>;
      for (int xs = xl_uv; xs <= xr_uv; ++xs) {
        const int ba = ba_row[xs - xl_uv];
        if (ba != 256) {
          const float ba_f = ba * scale_1_per_256;
          S::store(bufU_row, xs, (S::load(bufU_row, xs) + middle_shift) * ba_f + u_row[xs - xl_uv] * text_addend_to_float - middle_shift);
          S::store(bufV_row, xs, (S::load(bufV_row, xs) + middle_shift) * ba_f + v_row[xs - xl_uv] * text_addend_to_float - middle_shift);
        }
      }
      bufU_row   += pitchUV;
      bufV_row   += pitchUV;
      prep_row   += 3 * cw;
    }
  }
}


// YUY2: luma per pixel like planar; chroma is downsampled with the same 4:2:2 rowprep
// (chroma placement aware) and blend formula as ApplyPlanar_SoA's 8-bit 4:2:2 path, so the
// result equals that of YV16.
void Antialiaser::ApplyYUY2(BYTE* buf, int pitch, MaskMode maskMode) {
  if (dirty) {
    GetAlphaRect();
    xl &= -2; xr |= 1;
  }
  const int uv_width = w >> 1;
  // one chroma pixel of margin, see ApplyPlanar_SoA
  const int xl_uv = std::max((xl >> 1) - 1, 0);
  const int xr_uv = std::min((xr >> 1) + 1, uv_width - 1);
  const int soa_row_pitch = 4 * w_stride;
  const uint16_t* row_ptr = soa_buf + yb * soa_row_pitch;
  buf += pitch * yb;
  // chroma mask rows, prepared once per bitmap, see PrepareChroma; row r = luma row yb + r
  const int cw = std::max(xr_uv - xl_uv + 1, 0);
  const uint16_t* prep_row = PrepareChroma(maskMode, uv_width, xl_uv, xr_uv, yb, yt, 1);

  for (int y = yb; y <= yt; ++y) {
    const uint16_t* ba_y = row_ptr;
    const uint16_t* ry_y = row_ptr + w_stride;
    for (int x = xl; x <= xr; ++x) {
      const int ba = ba_y[x];
      if (ba != 256)
        buf[x * 2] = BYTE((buf[x * 2] * ba + ry_y[x]) >> 8);
    }
    const uint16_t* ba_row = prep_row;
    const uint16_t* u_row  = prep_row + cw;
    const uint16_t* v_row  = prep_row + 2 * cw;
    for (int xs = xl_uv; xs <= xr_uv; ++xs) {
      const int ba = ba_row[xs - xl_uv];
      if (ba != 256) {
        buf[xs * 4 + 1] = BYTE((buf[xs * 4 + 1] * ba + u_row[xs - xl_uv]) >> 8);
        buf[xs * 4 + 3] = BYTE((buf[xs * 4 + 3] * ba + v_row[xs - xl_uv]) >> 8);
      }
    }
    buf      += pitch;
    row_ptr  += soa_row_pitch;
    prep_row += 3 * cw;
  }
}


template<typename pixel_t, bool has_alpha>
void Antialiaser::ApplyRGB_packed(BYTE* buf, int pitch)
{
  if (dirty) GetAlphaRect();
  const uint16_t* row_ptr = soa_buf + yb * 4 * w_stride;
  buf += pitch * (h - yb - 1);  // packed RGB is stored bottom-up

  constexpr int pixel_step  = has_alpha ? 4 : 3;
  constexpr int alpha_shift = sizeof(pixel_t) == 1 ? 0 : 8;
  for (int y = yb; y <= yt; ++y) {
    const uint16_t* ba_row = row_ptr;
    const uint16_t* ry_row = row_ptr + w_stride;      // R addend
    const uint16_t* gu_row = row_ptr + 2 * w_stride;  // G addend
    const uint16_t* bv_row = row_ptr + 3 * w_stride;  // B addend
    for (int x = xl; x <= xr; ++x) {
      const int ba = ba_row[x];
      if (ba != 256) {
        pixel_t* buf2 = reinterpret_cast<pixel_t*>(buf) + (x * pixel_step);
        // ba + addend's weight can be slightly above 256; no effect at 8 bit
        constexpr int max_pixel = sizeof(pixel_t) == 1 ? 255 : 65535;
        buf2[0] = (pixel_t)std::min((buf2[0] * ba + (bv_row[x] << alpha_shift)) >> 8, max_pixel);  // B
        buf2[1] = (pixel_t)std::min((buf2[1] * ba + (gu_row[x] << alpha_shift)) >> 8, max_pixel);  // G
        buf2[2] = (pixel_t)std::min((buf2[2] * ba + (ry_row[x] << alpha_shift)) >> 8, max_pixel);  // R
      }
    }
    buf     -= pitch;  // packed RGB is bottom-up
    row_ptr += 4 * w_stride;
  }
}


// Returns the prepared chroma rows of the live rectangle, see uv_prep. Rebuilt only when the bitmap
// (GetAlphaRect), the mask mode (frame chroma placement) or the requested rows change; the rows are
// prepared with the full width row functions as before, so the result is the same.
const uint16_t* Antialiaser::PrepareChroma(MaskMode maskMode, int uv_width, int xl_uv, int xr_uv, int y0, int y1, int ystep)
{
  const int cw = xr_uv - xl_uv + 1;
  if (uv_prep_gen == alpha_gen && uv_prep_mode == (int)maskMode && uv_prep_uvw == uv_width && uv_prep_x0 == xl_uv &&
      uv_prep_cw == cw && uv_prep_y0 == y0 && uv_prep_y1 == y1 && uv_prep_ystep == ystep)
    return uv_prep.data();
  const int rows = (cw > 0 && y1 >= y0) ? (y1 - y0) / ystep + 1 : 0;
  uv_prep.resize((size_t)rows * 3 * std::max(cw, 0));
  const int soa_row_pitch = 4 * w_stride;
  for (int r = 0; r < rows; ++r) {
    const int y = y0 + r * ystep;
    const uint16_t* row_ptr = soa_buf + (size_t)y * soa_row_pitch;
    const uint16_t* ba_row = rowprep_fns[maskMode](row_ptr,                soa_row_pitch, uv_width, y, h - 1 - y, uv_buf_ba.data(), 0, 0, {});
    const uint16_t* u_row  = rowprep_fns[maskMode](row_ptr + 2 * w_stride, soa_row_pitch, uv_width, y, h - 1 - y, uv_buf_u.data(),  0, 0, {});
    const uint16_t* v_row  = rowprep_fns[maskMode](row_ptr + 3 * w_stride, soa_row_pitch, uv_width, y, h - 1 - y, uv_buf_v.data(),  0, 0, {});
    uint16_t* dst = uv_prep.data() + (size_t)r * 3 * cw;
    std::copy(ba_row + xl_uv, ba_row + xl_uv + cw, dst);
    std::copy(u_row  + xl_uv, u_row  + xl_uv + cw, dst + cw);
    std::copy(v_row  + xl_uv, v_row  + xl_uv + cw, dst + 2 * cw);
  }
  uv_prep_gen = alpha_gen; uv_prep_mode = (int)maskMode; uv_prep_uvw = uv_width; uv_prep_x0 = xl_uv;
  uv_prep_cw = cw; uv_prep_y0 = y0; uv_prep_y1 = y1; uv_prep_ystep = ystep;
  return uv_prep.data();
}


void Antialiaser::GetAlphaRect()
{
  dirty = false;
  if (++alpha_gen == 0) alpha_gen = 1; // 0 means "nothing prepared"
  const int srcpitch = (w + 4 + 3) & -4;
#if defined(INTEL_INTRINSICS) || defined(NEON_INTRINSICS)
  if (getalpharect_fn) {
    getalpharect_fn(lpAntialiasBits, soa_buf, w, h, w_stride, srcpitch,
                    textcolor, halocolor, xl, yt, xr, yb);
    return;
  }
#endif
  GetAlphaRect_select_scalar(noaa, interlaced)(
      lpAntialiasBits, soa_buf, w, h, w_stride, srcpitch,
      textcolor, halocolor, xl, yt, xr, yb);
}

#endif // #if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)



/*************************************
 *******   Show Frame Number    ******
 ************************************/

// ShowFrameNumber, ShowCRC32: the text is repeated in steps of size, so it has to be at least 1 after rounding.
// scale: 8 for GDI, its unit is 1/8 pixel.
static int get_repeated_text_size(double size_f, int scale, const char* name, IScriptEnvironment* env)
{
  const double size_scaled = size_f * scale + 0.5;
  if (std::isnan(size_f) || size_scaled < 1.0 || size_f > 1000000.0)
    env->ThrowError("%s: size must be between 1 and 1000000", name);
  return (int)size_scaled;
}

ShowFrameNumber::ShowFrameNumber(PClip _child, bool _scroll, int _offset, int _x, int _y, const char _fontname[],
                                 int _size, int _textcolor, int _halocolor, int font_width, int font_angle,
                                 bool _bold, bool _italic, bool _noaa, bool _gdi, IScriptEnvironment* env)
 : GenericVideoFilter(_child),
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  use_gdi(_gdi),
  antialiaser(_gdi ? std::make_unique<Antialiaser>(vi.width, vi.height, _fontname, _size,
    vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_textcolor) : _textcolor,
    vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_halocolor) : _halocolor,
    _bold, _italic, _noaa,
    env->GetCPUFlagsEx(), ChromaLocation_e::AVS_CHROMA_CENTER /*center is quick*/,
    font_width, font_angle, false) : nullptr),
#else
  use_gdi(false),
#endif
  scroll(_scroll), offset(_offset), size(_size), x(_x), y(_y),
  textcolor(vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_textcolor) : _textcolor),
  halocolor(vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_halocolor) : _halocolor),
  bold(_bold), italic(_italic), noaa(_noaa)
{
  chromaplacement = ChromaLocation_e::AVS_CHROMA_LEFT;

  if (!use_gdi) {
    current_font = GetBitmapFont(size, "Terminus", bold, false, env);
    if (current_font == nullptr) {
      current_font = GetBitmapFont(size, "", bold, false, env);
      if (current_font == nullptr)
        current_font = GetBitmapFont(size, "", !bold, false, env);
    }
  }
}

enum { DefXY = (int)0x80000000 };

PVideoFrame ShowFrameNumber::GetFrame(int n, IScriptEnvironment* env) {
  PVideoFrame frame = child->GetFrame(n, env);
  n+=offset;
  if (n < 0) return frame;

  char text[16];
  snprintf(text, sizeof(text), "%05d", n);
  text[15] = 0;

#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  if (use_gdi) {
    HDC hdc = antialiaser->GetDC();
    if (!hdc) return frame;
    env->MakeWritable(&frame);
    RECT r = { 0, 0, 32767, 32767 };
    FillRect(hdc, &r, (HBRUSH)GetStockObject(BLACK_BRUSH));
    if (x!=DefXY || y!=DefXY) {
      SetTextAlign(hdc, TA_BASELINE|TA_LEFT);
      TextOut(hdc, x+16, y+16, text, (int)strlen(text));
    } else if (scroll) {
      int n1 = vi.IsFieldBased() ? (n/2) : n;
      int y2 = size + size * (n1 % std::max(1, vi.height * 8 / size));
      SetTextAlign(hdc, TA_BASELINE | (child->GetParity(n) ? TA_LEFT : TA_RIGHT));
      TextOut(hdc, child->GetParity(n) ? 32 : vi.width*8+8, y2, text, (int)strlen(text));
    } else {
      SetTextAlign(hdc, TA_BASELINE | (child->GetParity(n) ? TA_LEFT : TA_RIGHT));
      int text_len = (int)strlen(text);
      for (int y2 = size; y2 < vi.height * 8; y2 += size)
        TextOut(hdc, child->GetParity(n) ? 32 : vi.width * 8 + 8, y2, text, text_len);
    }
    GdiFlush();
    antialiaser->Apply(vi, &frame, frame->GetPitch());
    return frame;
  }
#endif
  if (current_font == nullptr)
    return frame;
  env->MakeWritable(&frame);
  std::string s_utf8 = charToUtf8(text, true);
  if (x!=DefXY || y!=DefXY) {
    SimpleTextOutW(current_font.get(), vi, frame, x, y, s_utf8, false, textcolor, halocolor, true, 1, chromaplacement);
  } else if (scroll) {
    int n1 = vi.IsFieldBased() ? (n/2) : n;
    int y2 = size + size * (n1 % std::max(1, vi.height / size));
    if(child->GetParity(n))
      SimpleTextOutW(current_font.get(), vi, frame, 4, y2, s_utf8, false, textcolor, halocolor, true, 1, chromaplacement); // left
    else
      SimpleTextOutW(current_font.get(), vi, frame, vi.width - 1, y2, s_utf8, false, textcolor, halocolor, true, 3, chromaplacement); // right
  } else {
    // size-1 because of bottom alignment
    for (int y2 = size - 1; y2 < vi.height; y2 += size) {
      if (child->GetParity(n))
        SimpleTextOutW(current_font.get(), vi, frame, 4, y2, s_utf8, false, textcolor, halocolor, true, 1, chromaplacement); // bottom-left
      else
        SimpleTextOutW(current_font.get(), vi, frame, vi.width - 1, y2, s_utf8, false, textcolor, halocolor, true, 3, chromaplacement); // bottom-right
    }
  }
  return frame;
}


AVSValue __cdecl ShowFrameNumber::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  check_float_params(args, "ShowFrameNumber", { { 3, "x" }, { 4, "y" }, { 6, "size" }, { 9, "font_width" }, { 10, "font_angle" } }, env);
  PClip clip = args[0].AsClip();
  bool scroll = args[1].AsBool(false);
  const int offset = args[2].AsInt(0);
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  const bool gdi = args[14].AsBool(true);
  const int x = args[3].IsFloat() ? int(args[3].AsFloat() * (gdi ? 8 : 1) + 0.5) : DefXY;
  const int y = args[4].IsFloat() ? int(args[4].AsFloat() * (gdi ? 8 : 1) + 0.5) : DefXY;
  const char* font = args[5].AsString(gdi ? "Arial" : "Terminus");
  const int size = get_repeated_text_size(args[6].AsFloat(24), gdi ? 8 : 1, "ShowFrameNumber", env);
  const int font_width = int(args[9].AsFloat(0) * (gdi ? 8 : 1) + 0.5);
  const bool bold = args[11].AsBool(gdi);
#else
  const bool gdi = false;
  const int x = args[3].IsFloat() ? int(args[3].AsFloat() + 0.5) : DefXY;
  const int y = args[4].IsFloat() ? int(args[4].AsFloat() + 0.5) : DefXY;
  const char* font = args[5].AsString("Terminus");
  const int size = get_repeated_text_size(args[6].AsFloat(24), 1, "ShowFrameNumber", env);
  const int font_width = int(args[9].AsFloat(0) + 0.5);
  const bool bold = args[11].AsBool(false);
#endif
  const int text_color = args[7].AsInt(0xFFFF00);
  const int halo_color = args[8].AsInt(0);
  const int font_angle = int(args[10].AsFloat(0) * 10 + 0.5);
  const bool italic = args[12].AsBool(false);
  const bool noaa = args[13].AsBool(false);

  if ((x==DefXY) ^ (y==DefXY))
  env->ThrowError("ShowFrameNumber: both x and y position must be specified");

  return new ShowFrameNumber(clip, scroll, offset, x, y, font, size, text_color, halo_color, font_width, font_angle, bold, italic, noaa, gdi, env);
}





/*************************************
 *******   Show CRC32 Number    ******
 ************************************/

ShowCRC32::ShowCRC32(PClip _child, PClip _crc_child, bool _scroll, int _offset, int _x, int _y,
  const char _fontname[], int _size, int _textcolor, int _halocolor, int font_width, int font_angle,
  bool _bold, bool _italic, bool _noaa, bool _gdi,
  const char* channels, int _mode, bool _compatible_mode, int _showmode, IScriptEnvironment* env)
  : GenericVideoFilter(_child),
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  use_gdi(_gdi),
  antialiaser(_gdi ? std::make_unique<Antialiaser>(vi.width, vi.height, _fontname, _size,
    vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_textcolor) : _textcolor,
    vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_halocolor) : _halocolor,
    _bold, _italic, _noaa,
    env->GetCPUFlagsEx(), ChromaLocation_e::AVS_CHROMA_CENTER /*center is quick*/,
    font_width, font_angle, false) : nullptr),
#else
  use_gdi(false),
#endif
  crc_child(_crc_child),
  mode(_mode),
  compatible_mode(_compatible_mode),
  showmode(_showmode),
  scroll(_scroll), offset(_offset), size(_size), x(_x), y(_y),
  textcolor(vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_textcolor) : _textcolor),
  halocolor(vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_halocolor) : _halocolor),
  bold(_bold), italic(_italic), noaa(_noaa)
{

  doB = doG = doR = doA = doY = doU = doV = false;
  for (int k = 0; channels[k] != '\0'; ++k) {
    switch (channels[k]) {
    case 'B': case 'b': doB = true; break;
    case 'G': case 'g': doG = true; break;
    case 'R': case 'r': doR = true; break;
    case 'A': case 'a': doA = true; break;
    case 'Y': case 'y': doY = true; break;
    case 'U': case 'u': doU = true; break;
    case 'V': case 'v': doV = true; break;
    default: break;
    }
  }

  build_crc32_table();

  if (!use_gdi) {
    current_font = GetBitmapFont(size, "Terminus", bold, false, env);
    chromaplacement = ChromaLocation_e::AVS_CHROMA_LEFT;
    if (current_font == nullptr) {
      current_font = GetBitmapFont(size, "", bold, false, env);
      if (current_font == nullptr)
        current_font = GetBitmapFont(size, "", !bold, false, env);
    }
  }
}

void ShowCRC32::build_crc32_table(void) {
  for (uint32_t i = 0; i < 256; i++) {
    uint32_t ch = i;
    uint32_t crc = 0;
    for (size_t j = 0; j < 8; j++) {
      uint32_t b = (ch ^ crc) & 1;
      crc >>= 1;
      if (b) crc = crc ^ 0xEDB88320;
      ch >>= 1;
    }
    crc32_table[i] = crc;
  }
}

std::string ShowCRC32::compute_crc_text(PVideoFrame& crc_frame, std::vector<uint32_t>& out_values) const {
  out_values.clear();
  char buf[16];

  if (compatible_mode) {
    // Packed format, default parameters: hash the raw interleaved buffer directly.
    const uint8_t* ptr = crc_frame->GetReadPtr();
    int rowsize = crc_frame->GetRowSize();
    int pitch   = crc_frame->GetPitch();
    int height  = crc_frame->GetHeight();
    uint32_t crc = 0xFFFFFFFF;
    for (int y = 0; y < height; y++) {
      for (int x = 0; x < rowsize; x++) {
        uint32_t t = (ptr[x] ^ crc) & 0xFF;
        crc = (crc >> 8) ^ crc32_table[t];
      }
      ptr += pitch;
    }
    crc = ~crc;
    out_values.push_back(crc);
    snprintf(buf, sizeof(buf), "%08X", (unsigned int)crc);
    return buf;
  }

  const VideoInfo& crc_vi = crc_child->GetVideoInfo();

  struct PlaneEntry { int id; const char* label; bool active; };
  PlaneEntry entries[4];
  int nentries = 0;

  // IsYUVA includes IsYA
  if (crc_vi.IsYUV() || crc_vi.IsYUVA()) {
    entries[nentries++] = { PLANAR_Y, "Y", doY };
    if (crc_vi.NumComponents() > 1 && !crc_vi.IsYA()) { // YA.NumComponents() == 2, so no U/V planes
      entries[nentries++] = { PLANAR_U, "U", doU };
      entries[nentries++] = { PLANAR_V, "V", doV };
    }
    if (crc_vi.IsYUVA())
      entries[nentries++] = { PLANAR_A, "A", doA };
  } else { // PlanarRGB(A) — displayed in logical R,G,B,A order regardless of physical plane order
    entries[nentries++] = { PLANAR_R, "R", doR };
    entries[nentries++] = { PLANAR_G, "G", doG };
    entries[nentries++] = { PLANAR_B, "B", doB };
    if (crc_vi.IsPlanarRGBA())
      entries[nentries++] = { PLANAR_A, "A", doA };
  }

  if (mode == 0) {
    // Combined CRC over all selected planes in order
    uint32_t crc = 0xFFFFFFFF;
    for (int i = 0; i < nentries; i++) {
      if (!entries[i].active) continue;
      const uint8_t* ptr = crc_frame->GetReadPtr(entries[i].id);
      int rowsize = crc_frame->GetRowSize(entries[i].id);
      int pitch   = crc_frame->GetPitch(entries[i].id);
      int height  = crc_frame->GetHeight(entries[i].id);
      for (int y = 0; y < height; y++) {
        for (int x = 0; x < rowsize; x++) {
          uint32_t t = (ptr[x] ^ crc) & 0xFF;
          crc = (crc >> 8) ^ crc32_table[t];
        }
        ptr += pitch;
      }
    }
    crc = ~crc;
    out_values.push_back(crc);
    snprintf(buf, sizeof(buf), "%08X", (unsigned int)crc);
    return buf;
  } else {
    // Separate CRC per plane, displayed as "Y:XXXXXXXX U:XXXXXXXX ..."
    std::string result;
    for (int i = 0; i < nentries; i++) {
      if (!entries[i].active) continue;
      const uint8_t* ptr = crc_frame->GetReadPtr(entries[i].id);
      int rowsize = crc_frame->GetRowSize(entries[i].id);
      int pitch   = crc_frame->GetPitch(entries[i].id);
      int height  = crc_frame->GetHeight(entries[i].id);
      uint32_t crc = 0xFFFFFFFF;
      for (int y = 0; y < height; y++) {
        for (int x = 0; x < rowsize; x++) {
          uint32_t t = (ptr[x] ^ crc) & 0xFF;
          crc = (crc >> 8) ^ crc32_table[t];
        }
        ptr += pitch;
      }
      crc = ~crc;
      out_values.push_back(crc);
      if (!result.empty()) result += ' ';
      snprintf(buf, sizeof(buf), "%s:%08X", entries[i].label, (unsigned int)crc);
      result += buf;
    }
    return result;
  }
}


PVideoFrame ShowCRC32::GetFrame(int n, IScriptEnvironment* env) {
  PVideoFrame frame = child->GetFrame(n, env);
  PVideoFrame crc_frame = crc_child->GetFrame(n, env);
  n += offset;
  if (n < 0) return frame;

  std::vector<uint32_t> crc_vals;
  std::string crc_str = compute_crc_text(crc_frame, crc_vals);

  if (showmode >= 1) {
    env->MakePropertyWritable(&frame);
    AVSMap* avsmap = env->getFramePropsRW(frame);
    std::vector<int64_t> int64array(crc_vals.size());
    for (size_t i = 0; i < crc_vals.size(); i++)
      int64array[i] = static_cast<int64_t>(crc_vals[i]); // uint32 fits non-negative in int64
    env->propSetIntArray(avsmap, "ShowCRC32", int64array.data(), (int)int64array.size());
  }

  if (showmode == 2)
    return frame;

  const char* text = crc_str.c_str();

#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  if (use_gdi) {
    HDC hdc = antialiaser->GetDC();
    if (!hdc) return frame;
    env->MakeWritable(&frame);
    RECT r = { 0, 0, 32767, 32767 };
    FillRect(hdc, &r, (HBRUSH)GetStockObject(BLACK_BRUSH));
    if (x != DefXY || y != DefXY) {
      SetTextAlign(hdc, TA_BASELINE | TA_LEFT);
      TextOut(hdc, x + 16, y + 16, text, (int)strlen(text));
    } else if (scroll) {
      int n1 = vi.IsFieldBased() ? (n / 2) : n;
      int y2 = size + size * (n1 % std::max(1, vi.height * 8 / size));
      SetTextAlign(hdc, TA_BASELINE | (child->GetParity(n) ? TA_LEFT : TA_RIGHT));
      TextOut(hdc, child->GetParity(n) ? 32 : vi.width * 8 + 8, y2, text, (int)strlen(text));
    } else {
      SetTextAlign(hdc, TA_BASELINE | (child->GetParity(n) ? TA_LEFT : TA_RIGHT));
      int text_len = (int)strlen(text);
      for (int y2 = size; y2 < vi.height * 8; y2 += size)
        TextOut(hdc, child->GetParity(n) ? 32 : vi.width * 8 + 8, y2, text, text_len);
    }
    GdiFlush();
    antialiaser->Apply(vi, &frame, frame->GetPitch());
    return frame;
  }
#endif
  if (current_font == nullptr)
    return frame;
  env->MakeWritable(&frame);
  std::string s_utf8 = charToUtf8(text, true);
  if (x != DefXY || y != DefXY) {
    SimpleTextOutW(current_font.get(), vi, frame, x, y, s_utf8, false, textcolor, halocolor, true, 1, chromaplacement);
  } else if (scroll) {
    int n1 = vi.IsFieldBased() ? (n / 2) : n;
    int y2 = size + size * (n1 % std::max(1, vi.height / size));
    if (child->GetParity(n))
      SimpleTextOutW(current_font.get(), vi, frame, 4, y2, s_utf8, false, textcolor, halocolor, true, 1, chromaplacement); // left
    else
      SimpleTextOutW(current_font.get(), vi, frame, vi.width - 1, y2, s_utf8, false, textcolor, halocolor, true, 3, chromaplacement); // right
  } else {
    for (int y2 = size; y2 < vi.height; y2 += size) {
      if (child->GetParity(n))
        SimpleTextOutW(current_font.get(), vi, frame, 4, y2, s_utf8, false, textcolor, halocolor, true, 1, chromaplacement); // left
      else
        SimpleTextOutW(current_font.get(), vi, frame, vi.width - 1, y2, s_utf8, false, textcolor, halocolor, true, 3, chromaplacement); // right
    }
  }
  return frame;
}


AVSValue __cdecl ShowCRC32::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  check_float_params(args, "ShowCRC32", { { 3, "x" }, { 4, "y" }, { 6, "size" }, { 9, "font_width" }, { 10, "font_angle" } }, env);
  PClip original = args[0].AsClip();
  const VideoInfo& vi = original->GetVideoInfo();

  // Compatible mode: packed format, no explicit channels/mode — hash raw interleaved buffer.
  const bool is_packed = vi.IsYUY2() || vi.IsRGB24() || vi.IsRGB32() || vi.IsRGB48() || vi.IsRGB64();
  const bool compatible_mode = is_packed && !args[14].Defined() && !args[15].Defined();

  // Build a planar CRC child so per-plane access works for packed formats.
  PClip crc_child;
  if (!compatible_mode && vi.IsYUY2()) {
    AVSValue a[1] = { original };
    crc_child = env->Invoke("ConvertToYV16", AVSValue(a, 1)).AsClip();
  } else if (!compatible_mode && (vi.IsRGB32() || vi.IsRGB64())) {
    AVSValue a[1] = { original };
    crc_child = env->Invoke("ConvertToPlanarRGBA", AVSValue(a, 1)).AsClip();
  } else if (!compatible_mode && (vi.IsRGB24() || vi.IsRGB48())) {
    AVSValue a[1] = { original };
    crc_child = env->Invoke("ConvertToPlanarRGB", AVSValue(a, 1)).AsClip();
  } else {
    crc_child = original;
  }

  const VideoInfo& crc_vi = crc_child->GetVideoInfo();
  const char* default_channels = crc_vi.IsRGB() ? "RGBA" : "YUVA";
  const char* channels = args[14].AsString(default_channels);
  const int mode = args[15].AsInt(0);
  const int showmode = args[16].AsInt(0);
  if (showmode < 0 || showmode > 2)
    env->ThrowError("ShowCRC32: showmode must be 0, 1 or 2");

#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  const bool gdi = args[17].AsBool(true);
  const int x = args[3].IsFloat() ? int(args[3].AsFloat() * (gdi ? 8 : 1) + 0.5) : DefXY;
  const int y = args[4].IsFloat() ? int(args[4].AsFloat() * (gdi ? 8 : 1) + 0.5) : DefXY;
  const char* font = args[5].AsString(gdi ? "Arial" : "Terminus");
  const int size = get_repeated_text_size(args[6].AsFloat(24), gdi ? 8 : 1, "ShowCRC32", env);
  const int font_width = int(args[9].AsFloat(0) * (gdi ? 8 : 1) + 0.5);
  const bool bold = args[11].AsBool(gdi);
#else
  const bool gdi = false;
  const int x = args[3].IsFloat() ? int(args[3].AsFloat() + 0.5) : DefXY;
  const int y = args[4].IsFloat() ? int(args[4].AsFloat() + 0.5) : DefXY;
  const char* font = args[5].AsString("Terminus");
  const int size = get_repeated_text_size(args[6].AsFloat(24), 1, "ShowCRC32", env);
  const int font_width = int(args[9].AsFloat(0) + 0.5);
  const bool bold = args[11].AsBool(false);
#endif
  const int text_color = args[7].AsInt(0xFFFF00);
  const int halo_color = args[8].AsInt(0);
  const int font_angle = int(args[10].AsFloat(0) * 10 + 0.5);
  const bool italic = args[12].AsBool(false);
  const bool noaa   = args[13].AsBool(false);

  if ((x == DefXY) ^ (y == DefXY))
    env->ThrowError("ShowCRC32: both x and y position must be specified");

  return new ShowCRC32(original, crc_child,
    args[1].AsBool(false), args[2].AsInt(0),
    x, y, font, size, text_color, halo_color, font_width, font_angle,
    bold, italic, noaa, gdi, channels, mode, compatible_mode, showmode, env);
}







/***********************************
 *******   Show SMPTE code    ******
 **********************************/

ShowSMPTE::ShowSMPTE(PClip _child, double _rate, const char* offset, int _offset_f, int _x, int _y, const char _fontname[],
                     int _size, int _textcolor, int _halocolor, int font_width, int font_angle, bool _bold, bool _italic, bool _noaa, bool _gdi, IScriptEnvironment* env)
  : GenericVideoFilter(_child),
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  use_gdi(_gdi),
  antialiaser(_gdi ? std::make_unique<Antialiaser>(vi.width, vi.height, _fontname, _size,
    vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_textcolor) : _textcolor,
    vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_halocolor) : _halocolor,
    _bold, _italic, _noaa,
    env->GetCPUFlagsEx(), ChromaLocation_e::AVS_CHROMA_CENTER /*center is quick*/,
    font_width, font_angle, false) : nullptr),
#else
  use_gdi(false),
#endif
  x(_x), y(_y),
  textcolor(vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_textcolor) : _textcolor),
  halocolor(vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_halocolor) : _halocolor),
  bold(_bold), italic(_italic), noaa(_noaa)
{
  if (!use_gdi) {
    current_font = GetBitmapFont(_size, "Terminus", bold, false, env);
    chromaplacement = ChromaLocation_e::AVS_CHROMA_LEFT;
    if (current_font == nullptr) {
      current_font = GetBitmapFont(_size, "", bold, false, env);
      if (current_font == nullptr)
        current_font = GetBitmapFont(_size, "", !bold, false, env);
    }
  }
  int off_f, off_sec, off_min, off_hour;

  if (std::isnan(_rate) || _rate < 0.0 || _rate > 1000000.0)
    env->ThrowError("ShowSMPTE: rate argument must be 23.976, 29.97 or an integer");

  rate = int(_rate + 0.5);
  dropframe = false;
  if (_rate > 23.975 && _rate < 23.977) { // Pulldown drop frame rate
    rate = 24;
    dropframe = true;
  }
  else if (_rate > 29.969 && _rate < 29.971) {
    rate = 30;
    dropframe = true;
  }
  else if (_rate > 47.951 && _rate < 47.953) {
    rate = 48;
    dropframe = true;
  }
  else if (_rate > 59.939 && _rate < 59.941) {
    rate = 60;
    dropframe = true;
  }
  else if (_rate > 119.879 && _rate < 119.881) {
    rate = 120;
    dropframe = true;
  }
  else if (fabs(_rate - rate) > 0.001) {
    env->ThrowError("ShowSMPTE: rate argument must be 23.976, 29.97 or an integer");
  }

  if (offset) {
  if (strlen(offset)!=11 || offset[2] != ':' || offset[5] != ':' || offset[8] != ':')
    env->ThrowError("ShowSMPTE:  offset should be of the form \"00:00:00:00\" ");
  if (!isAsciiDigit(offset[0]) || !isAsciiDigit(offset[1]) || !isAsciiDigit(offset[3]) || !isAsciiDigit(offset[4])
   || !isAsciiDigit(offset[6]) || !isAsciiDigit(offset[7]) || !isAsciiDigit(offset[9]) || !isAsciiDigit(offset[10]))
    env->ThrowError("ShowSMPTE:  offset should be of the form \"00:00:00:00\" ");

  off_hour = atoi(offset);

  off_min = atoi(offset+3);
  if (off_min > 59)
    env->ThrowError("ShowSMPTE:  make sure that the number of minutes in the offset is in the range 0..59");

  off_sec = atoi(offset+6);
  if (off_sec > 59)
    env->ThrowError("ShowSMPTE:  make sure that the number of seconds in the offset is in the range 0..59");

  off_f = atoi(offset+9);
  if (off_f >= rate)
    env->ThrowError("ShowSMPTE:  make sure that the number of frames in the offset is in the range 0..%d", rate-1);

  offset_f = off_f + rate*(off_sec + 60*off_min + 3600*off_hour);
  if (dropframe) {
    if (rate == 30) {
    int c = 0;
    c = off_min + 60*off_hour;  // number of drop events
    c -= c/10; // less non-drop events on 10 minutes
    c *=2; // drop 2 frames per drop event
    offset_f -= c;
    }
    else {
//  Need to cogitate with the guys about this
//  gotta drop 86.3 counts per hour. So until
//  a proper formula is found, just wing it!
    offset_f -= 2 * ((offset_f+1001)/2002);
    }
  }
  }
  else {
  offset_f = _offset_f;
  }
}


PVideoFrame __stdcall ShowSMPTE::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame frame = child->GetFrame(n, env);
  n+=offset_f;
  if (n < 0) return frame;

  if (dropframe) {
    if ((rate == 30) || (rate == 60) || (rate == 120)) {
  // at 10:00, 20:00, 30:00, etc. nothing should happen if offset=0
    const int f = rate/30;
    const int r = n % f;
    n /= f;

    const int high = n / 17982;
    int low = n % 17982;
    if (low>=2)
    low += 2 * ((low-2) / 1798);
    n = high * 18000 + low;

    n = f*n + r;
  }
  else {
//  Needs some cogitating
    n += 2 * ((n+1001)/2002);
  }
  }

  char text[32];

  if (rate > 0) {
    int frames = n % rate;
    int sec = n/rate;
    int min = sec/60;
    int hour = sec/3600;

    snprintf(text, sizeof(text),
              rate>99 ? "%02d:%02d:%02d:%03d" : "%02d:%02d:%02d:%02d",
              hour, min%60, sec%60, frames);
  }
  else {
    int ms = (int)(((int64_t)n * vi.fps_denominator * 1000 / vi.fps_numerator)%1000);
    int sec = (int)((int64_t)n * vi.fps_denominator / vi.fps_numerator);
    int min = sec/60;
    int hour = sec/3600;

    snprintf(text, sizeof(text), "%02d:%02d:%02d.%03d", hour, min%60, sec%60, ms);
  }
  text[15] = 0;

#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  if (use_gdi) {
    HDC hdc = antialiaser->GetDC();
    if (!hdc) return frame;
    env->MakeWritable(&frame);
    SetTextAlign(hdc, TA_BASELINE|TA_CENTER);
    TextOut(hdc, x+16, y+16, text, (int)strlen(text));
    GdiFlush();
    antialiaser->Apply(vi, &frame, frame->GetPitch());
    return frame;
  }
#endif
  if (current_font == nullptr)
    return frame;
  env->MakeWritable(&frame);
  const bool utf8 = true;
  auto s_utf8 = charToUtf8(text, utf8);
  SimpleTextOutW(current_font.get(), vi, frame, x + 2, y + 2, s_utf8, true, textcolor, halocolor, false, 2 /* V baseline H center */, chromaplacement);
  return frame;
}

AVSValue __cdecl ShowSMPTE::CreateSMTPE(AVSValue args, void*, IScriptEnvironment* env)
{
  check_float_params(args, "ShowSMPTE", { { 1, "fps" }, { 4, "x" }, { 5, "y" }, { 7, "size" }, { 10, "font_width" }, { 11, "font_angle" } }, env);
  PClip clip = args[0].AsClip();
  const VideoInfo& arg0vi = args[0].AsClip()->GetVideoInfo();
  double def_rate = (double)arg0vi.fps_numerator / arg0vi.fps_denominator;
  double dfrate = args[1].AsDblDef(def_rate);
  const char* offset = args[2].AsString(0);
  const int offset_f = args[3].AsInt(0);
  const int xreal = arg0vi.width/2;
  const int yreal = arg0vi.height-8;
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  const bool gdi = args[15].AsBool(true);
  const int x = int(args[4].AsDblDef(xreal) * (gdi ? 8 : 1) + 0.5);
  const int y = int(args[5].AsDblDef(yreal) * (gdi ? 8 : 1) + 0.5);
  const char* font = args[6].AsString(gdi ? "Arial" : "Terminus");
  const int size = int(args[7].AsFloat(24) * (gdi ? 8 : 1) + 0.5);
  const int font_width = int(args[10].AsFloat(0) * (gdi ? 8 : 1) + 0.5);
  const bool bold = args[12].AsBool(gdi);
#else
  const bool gdi = false;
  const int x = int(args[4].AsDblDef(xreal) + 0.5);
  const int y = int(args[5].AsDblDef(yreal) + 0.5);
  const char* font = args[6].AsString("Terminus");
  const int size = int(args[7].AsFloat(24) + 0.5);
  const int font_width = int(args[10].AsFloat(0) + 0.5);
  const bool bold = args[12].AsBool(false);
#endif
  const int text_color = args[8].AsInt(0xFFFF00);
  const int halo_color = args[9].AsInt(0);
  const int font_angle = int(args[11].AsFloat(0)*10+0.5);
  const bool italic = args[13].AsBool(false);
  const bool noaa = args[14].AsBool(false);

  return new ShowSMPTE(clip, dfrate, offset, offset_f, x, y, font, size, text_color, halo_color, font_width, font_angle, bold, italic, noaa, gdi, env);
}

AVSValue __cdecl ShowSMPTE::CreateTime(AVSValue args, void*, IScriptEnvironment* env)
{
  check_float_params(args, "ShowTime", { { 2, "x" }, { 3, "y" }, { 5, "size" }, { 8, "font_width" }, { 9, "font_angle" } }, env);
  PClip clip = args[0].AsClip();
  const int offset_f = args[1].AsInt(0);
  const int xreal = args[0].AsClip()->GetVideoInfo().width/2;
  const int yreal = args[0].AsClip()->GetVideoInfo().height-8;
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  const bool gdi = args[13].AsBool(true);
  const int x = int(args[2].AsDblDef(xreal) * (gdi ? 8 : 1) + 0.5);
  const int y = int(args[3].AsDblDef(yreal) * (gdi ? 8 : 1) + 0.5);
  const char* font = args[4].AsString(gdi ? "Arial" : "Terminus");
  const int size = int(args[5].AsFloat(24) * (gdi ? 8 : 1) + 0.5);
  const int font_width = int(args[8].AsFloat(0) * (gdi ? 8 : 1) + 0.5);
  const bool bold = args[10].AsBool(gdi);
#else
  const bool gdi = false;
  const int x = int(args[2].AsDblDef(xreal) + 0.5);
  const int y = int(args[3].AsDblDef(yreal) + 0.5);
  const char* font = args[4].AsString("Terminus");
  const int size = int(args[5].AsFloat(24) + 0.5);
  const int font_width = int(args[8].AsFloat(0) + 0.5);
  const bool bold = args[10].AsBool(false);
#endif
  const int text_color = args[6].AsInt(0xFFFF00);
  const int halo_color = args[7].AsInt(0);
  const int font_angle = int(args[9].AsFloat(0)*10+0.5);
  const bool italic = args[11].AsBool(false);
  const bool noaa = args[12].AsBool(false);

  return new ShowSMPTE(clip, 0.0, NULL, offset_f, x, y, font, size, text_color, halo_color, font_width, font_angle, bold, italic, noaa, gdi, env);
}





#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)

/***********************************
 *******   Subtitle Filter    ******
 **********************************/

Subtitle::Subtitle( PClip _child, const char _text[], int _x, int _y, int _firstframe,
                    int _lastframe, const char _fontname[], int _size, int _textcolor,
                    int _halocolor, int _align, int _spc, bool _multiline, int _lsp,
                    int _font_width, int _font_angle, bool _interlaced, const char _font_filename[], const bool _utf8,
                    const bool _bold, const bool _italic, const bool _noaa, int _chromaplacement, IScriptEnvironment* env)
 : GenericVideoFilter(_child),
  x(_x), y(_y),
  firstframe(_firstframe), lastframe(_lastframe), size(_size),
  lsp(_lsp), font_width(_font_width), font_angle(_font_angle), multiline(_multiline), interlaced(_interlaced),
  textcolor(vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_textcolor) : _textcolor),
  halocolor(vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_halocolor) : _halocolor),
  align(_align), spc(_spc),
  fontname(_fontname), text(_text), font_filename(_font_filename), utf8(_utf8),
  bold(_bold), italic(_italic), noaa(_noaa),
  // here we allow any chroma location; the Antialiaser maps it to its implemented mask kernels
  chromaplacement(_chromaplacement),
  antialiaser(nullptr)
{
  if (*font_filename) {
    int added_font_count = AddFontResourceEx(
      font_filename, // font file name
      FR_PRIVATE,    // font characteristics
      NULL);
    if (added_font_count == 0)
      env->ThrowError("SubTitle: font %s not found", font_filename);
  }
}



Subtitle::~Subtitle(void)
{
  delete antialiaser;
  if (font_filename) {
    RemoveFontResourceEx(
      font_filename, // name of font file
      FR_PRIVATE,    // font characteristics
      NULL           // Reserved.
    );
  }
}



PVideoFrame Subtitle::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame frame = child->GetFrame(n, env);

  if (n >= firstframe && n <= lastframe) {
    env->MakeWritable(&frame);
    if (!antialiaser) // :FIXME: CriticalSection
      InitAntialiaser(env);
    if (antialiaser) {
      antialiaser->Apply(vi, &frame, frame->GetPitch());
      // Release all the windows drawing stuff
      // and just keep the alpha calcs
      antialiaser->FreeDC();
    }
  }
  // if we get far enough away from the frames we're supposed to
  // subtitle, then junk the buffered drawing information
  if (antialiaser && (n < firstframe-10 || n > lastframe+10 || n == vi.num_frames-1)) {
    delete antialiaser;
    antialiaser = 0; // :FIXME: CriticalSection
  }

  return frame;
}

AVSValue __cdecl Subtitle::Create(AVSValue args, void*, IScriptEnvironment* env)
{
    check_float_params(args, "Subtitle", { { 2, "x" }, { 3, "y" }, { 7, "size" }, { 13, "font_width" }, { 14, "font_angle" } }, env);
    PClip clip = args[0].AsClip();
    const char* text = args[1].AsString();
    const int first_frame = args[4].AsInt(0);
    const int last_frame = args[5].AsInt(clip->GetVideoInfo().num_frames-1);
    const char* font = args[6].AsString("Arial");
    const int size = int(args[7].AsFloat(18)*8+0.5);
    const int text_color = args[8].AsInt(0xFFFF00);
    const int halo_color = args[9].AsInt(0);
    const int align = args[10].AsInt(args[2].AsFloat(0)==-1?2:7);
    const int spc = args[11].AsInt(0);
    const bool multiline = args[12].Defined();
    const int lsp = args[12].AsInt(0);
    const int font_width = int(args[13].AsFloat(0)*8+0.5);
    const int font_angle = int(args[14].AsFloat(0)*10+0.5);
    const bool interlaced = args[15].AsBool(false);
    const char* font_filename = args[16].AsString("");
    const bool utf8 = args[17].AsBool(false);
    const bool bold = args[18].AsBool(true);
    const bool italic = args[19].AsBool(false);
    const bool noaa = args[20].AsBool(false);
    const char* placement_name = args[21].AsString(nullptr);
    const bool gdi = args[22].AsBool(true);

    if (!gdi)
      return SimpleText::Create(args, nullptr, env);

    // `placement`: same syntax, precedence and default as ConvertToYUV4xx's ChromaInPlacement
    // (explicit -> _ChromaLocation -> format default).
    // The Antialiaser maps it to the nearest implemented mask kernel, same as Overlay/Layer.
    const int ChromaLocation_In = ResolveChromaLocation(clip, placement_name, env);

    if ((align < 1) || (align > 9))
     env->ThrowError("Subtitle: Align values are 1 - 9 mapped to your numeric pad");

    const int subtitle_default_x = 8;

    int defx, defy;
    bool x_center = false;
    bool y_center = false;

    switch (align) {
    case 1: case 4: case 7: defx = subtitle_default_x; break;
    case 2: case 5: case 8:
      defx = 0; // n/a if not set later
      x_center = true;
      break;
    case 3: case 6: case 9: defx = clip->GetVideoInfo().width - subtitle_default_x; break;
    default: defx = subtitle_default_x; break;
    }

    switch (align) {
    case 1: case 2: case 3: defy = clip->GetVideoInfo().height - 2; break; // bottom alignment 2 pixel above
    case 4: case 5: case 6:
      defy = 0; // n/a if not set later
      y_center = true;
      break;
    case 7: case 8: case 9: defy = 0; break;
    default: defy = (size + 4) / 8; break;
    }

    const bool isXdefined = args[2].Defined();
    const bool isYdefined = args[3].Defined();

    int x = int(args[2].AsDblDef(defx)*8+0.5);
    int y = int(args[3].AsDblDef(defy)*8+0.5);

    if (!isXdefined && x_center)
      x = (clip->GetVideoInfo().width >> 1) * 8;

    if (!isYdefined && y_center)
      y = (clip->GetVideoInfo().height >> 1) * 8;

    return new Subtitle(clip, text, x, y, first_frame, last_frame, font, size, text_color,
                      halo_color, align, spc, multiline, lsp, font_width, font_angle, interlaced, font_filename, utf8,
                      bold, italic, noaa, ChromaLocation_In, env);
}

// multiline separator: string contains '\' and 'n' characters explicitely
// SubTitle compatibility: literal "\n" means line break, but "\\n" means that literal "\n" will be printed
// Since 3.7.4 the C style LF '\n' or CR LF ('\r' and '\n') always results in new line
static std::vector<std::string> SplitLines(const char* text, bool multiline_by_param) {
  std::string s = text;
  std::vector<std::string> lines;
  size_t start = 0;
  size_t length = s.length();

  for (size_t i = 0; i < length; ++i) {

    if (multiline_by_param && s[i] == '\\') {
      if (i + 1 < length && s[i + 1] == 'n') {
        if (i > 0 && s[i - 1] == '\\') {
          // "\\n" case: keep as literal "\n"
          i++;
        }
        else {
          // "\n" case: split the line
          lines.push_back(s.substr(start, i - start));
          start = i + 2;
          i++;
        }
      }
    }
    else if (s[i] == '\n') {
      // Usual line feed '\n' case: split the line
      lines.push_back(s.substr(start, i - start));
      start = i + 1;
    }
    else if (s[i] == '\r' && i + 1 < length && s[i + 1] == '\n') {
      // Windows-style CR LF case: split the line
      lines.push_back(s.substr(start, i - start));
      start = i + 2;
      i++;
    }
  }

  // Add the last line if it's not empty
  if (start < length) {
    lines.push_back(s.substr(start));
  }

  return lines;
}

static int CorrectYbyTextAndAlignment(int real_y, int align, int fontsize, int lsp, size_t line_count)
{
  // note: we do not really have a vertical center alignment for multiline strings since it means not centering.
  // TA_BASELINE is aligning (x,y) to the character's baseline: letters like g, y and q would reach below that baseline)

  // when multiline, bottom and vertically centered cases affect starting y
  if (align == 1 || align == 2 || align == 3) // bottom
    real_y -= (fontsize + lsp) * ((int)line_count - 1);
  else if (align == 4 || align == 5 || align == 6)
    real_y -= ((fontsize + lsp) * ((int)line_count - 1) + 1) / 2;
  return real_y;
}

void Subtitle::InitAntialiaser(IScriptEnvironment* env)
{
  antialiaser = new Antialiaser(vi.width, vi.height, fontname, size, textcolor, halocolor, bold, italic, noaa,
    env->GetCPUFlagsEx(), chromaplacement,
    font_width, font_angle, interlaced);

  int real_x = x;
  int real_y = y;
  unsigned int al = 0;
  std::vector<std::string> lines;

  HDC hdcAntialias = antialiaser->GetDC();
  if (!hdcAntialias) goto GDIError;

  switch (align) // This spec where [X, Y] is relative to the text (inverted logic)
  { case 1: al = TA_BOTTOM   | TA_LEFT; break;		// .----
    case 2: al = TA_BOTTOM   | TA_CENTER; break;	// --.--
    case 3: al = TA_BOTTOM   | TA_RIGHT; break;		// ----.
    case 4: al = TA_BASELINE | TA_LEFT; break;		// .____
    case 5: al = TA_BASELINE | TA_CENTER; break;	// __.__
    case 6: al = TA_BASELINE | TA_RIGHT; break;		// ____.
    case 7: al = TA_TOP      | TA_LEFT; break;		// `----
    case 8: al = TA_TOP      | TA_CENTER; break;	// --`--
    case 9: al = TA_TOP      | TA_RIGHT; break;		// ----`
    default: al= TA_BASELINE | TA_LEFT; break;		// .____
  }
  if (SetTextCharacterExtra(hdcAntialias, spc) == 0x80000000) goto GDIError;
  if (SetTextAlign(hdcAntialias, al) == GDI_ERROR) goto GDIError;

  // multiline is filter parameter, true when lsp is given.
  // 3.7.4 real LF or CR LF breaks line unconditionally.
  lines = SplitLines(text, multiline);
  if (lines.size() == 0) return;
  real_y = CorrectYbyTextAndAlignment(real_y, align, size, lsp, lines.size()); // find literal \ n for LF, not real LF 0x0A

  if (utf8) {
    // Test:
    // Title="Cherry blossom "+CHR($E6)+CHR($A1)+CHR($9C)+CHR($E3)+CHR($81)+CHR($AE)+CHR($E8)+CHR($8A)+CHR($B1)
    // SubTitle(Title, utf8 = true)
    int y_inc = real_y + 16;
    for(auto s : lines) {
      auto textw = Utf8ToWideChar(s.c_str());
      if (!TextOutW(hdcAntialias, real_x + 16, y_inc, textw.get(), (int)wcslen(textw.get())))
        goto GDIError;
      y_inc += size + lsp;
    }

  }
  else {
    int y_inc = real_y + 16;
    for (auto s : lines) {
      if (!TextOut(hdcAntialias, real_x + 16, y_inc, s.c_str(), (int)s.length()))
        goto GDIError;
      y_inc += size + lsp;
    }
  }
  if (!GdiFlush()) goto GDIError;
  return;

GDIError:
  delete antialiaser;
  antialiaser = 0;

  env->ThrowError("Subtitle: GDI or Insufficient Memory Error");
}



#endif

static int CalcFontSizeForInfo(int w, int h, bool autolarge, int upper_limit, bool gdi)
{
  // if frame is smaller than minimum then font size will be decreased proportionally
  // normalized to 640x480 @fontsize=15:
  // 14 lines @height=15 takes ~480/2 pixels (half vertical screens)
  // Info screen takes horizontally ~0.6 * 640 pixels at font size 15

#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  const int min_font_size = gdi ? 1 : 12;
  const int max_font_size = gdi ? 255 : 32;
  const int reference_font_size = gdi ? 15 : 18;
  const int reference_font_width = gdi ? 8 : 10;
#else
  AVS_UNUSED(gdi);
  const int min_font_size = 12;
  const int max_font_size = 32;
  const int reference_font_size = 18; // 16x8 or 18x10, latter is more visible
  const int reference_font_width = 10;
#endif
  // knowing that a usual Info() is 45x15 characters, plus a margin
  const int reference_min_height = 15 * reference_font_size;
  const int reference_min_width = 48 * reference_font_width; // (45 + margin) characters

  // 0..reference_min_width      :decrease (as always in Avs)
  // reference_min_width ... 640 : constant size
  // 640+                        : enlarge when autolarge is enabled or else constant size

  int w_restricted_font_size;
  if (w < reference_min_width)
    w_restricted_font_size = (reference_font_size * w) / reference_min_width;
  else if (w >= 640 && autolarge)
    w_restricted_font_size = reference_font_size * w / 640;
  else
    w_restricted_font_size = reference_font_size;

  int h_restricted_font_size;
  if (h < reference_min_height)
    h_restricted_font_size = (reference_font_size * h) / reference_min_height;
  else if (h >= 480 && autolarge)
    h_restricted_font_size = reference_font_size * h / 480;
  else
    h_restricted_font_size = reference_font_size;

  int effective_font_size = (w_restricted_font_size < h_restricted_font_size) ? w_restricted_font_size : h_restricted_font_size;

  effective_font_size = std::max(effective_font_size, min_font_size);
  if (upper_limit > 0)
    effective_font_size = std::min(effective_font_size, max_font_size);

#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  return gdi ? effective_font_size * 8 : effective_font_size / 2 * 2;
#else
  return effective_font_size / 2 * 2; // no odd sized fixed fonts atm.
#endif

}

/***********************************
 *******   SimpleText Filter   *****
 ***********************************/

SimpleText::SimpleText(PClip _child, const char _text[], int _x, int _y, int _firstframe,
  int _lastframe, const char _fontname[], int _size, int _textcolor,
  int _halocolor, int _align, int _spc, bool _multiline, int _lsp,
  int _font_width, int _font_angle, bool _interlaced, const char _font_filename[],
  const bool _utf8, const bool _bold, const int _chromalocation,
  IScriptEnvironment* env)
  : GenericVideoFilter(_child),
  x(_x), y(_y),
  firstframe(_firstframe), lastframe(_lastframe), size(_size), lsp(_lsp),
  multiline(_multiline),
  textcolor(vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_textcolor) : _textcolor),
  halocolor(vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_halocolor) : _halocolor), // not supported
  align(_align),
  halocolor_orig(_halocolor),
  fontname(_fontname),
  text(_text),
  // spc(_spc), font_width(_font_width), font_angle(_font_angle), interlaced(_interlaced),
  font_filename(_font_filename), utf8(_utf8),
  bold(_bold),
  chromalocation(_chromalocation)
{

  if (*font_filename) {
    // external font file
    // developer utility: negative size saves the loaded BDF font as embeddable C++ source, see BitmapFont::SaveAsC
    bool debugSave = size < 0;
    current_font = GetBitmapFont(0, font_filename, false, debugSave, env); // 0: size n/a
    if (current_font == nullptr)
      env->ThrowError("SimpleText: file %s not found or unknown file format", font_filename);
  }
  else
  {
    // internal font
    if (fontname) {
      current_font = GetBitmapFont(size, fontname, bold, false, env); // 12, "Terminus"
      if (current_font == nullptr)
        env->ThrowError("SimpleText: internal font name %s in size %d not found", fontname, size);
    }
    else {
      // size
      current_font = GetBitmapFont(size, "", bold, false, env); // 12, ""
      if (current_font == nullptr)
        env->ThrowError("SimpleText: fixed font size %d not found", size);
    }
  }
}



SimpleText::~SimpleText(void)
{
  // nothing here yet
}


PVideoFrame SimpleText::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame frame = child->GetFrame(n, env);

  if (n >= firstframe && n <= lastframe) {
    env->MakeWritable(&frame);

    int real_x = x;
    int real_y = y;

    // Test:
    // Title="Cherry blossom "+CHR($E6)+CHR($A1)+CHR($9C)+CHR($E3)+CHR($81)+CHR($AE)+CHR($E8)+CHR($8A)+CHR($B1)
    std::string s(text);

    if (multiline) { // filter parameter, true when lsp is given
      // multiline case: string contains '\' and 'n' characters explicitely
      // SubTitle compatibility: literal "\n" means line break, but "\\n" means that literal "\n" will be printed
      // Thus we replace two-character literal "\n" to \n (0x0A) then when "\" and \n found, we change it back to literal "\n"
      size_t index = 0;
      while (true) {
        index = s.find("\\n", index);
        if (index == std::string::npos) break;
        s.replace(index, 1, "\n");
        s.erase(index + 1, 1); // two characters replaced by a single one, erase at the second position
        index += 1; // length of the string to replace
      }
      // '\' and '\n' back to literal "\n"
      index = 0;
      while (true) {
        index = s.find("\\\n", index); // yes, \ and \n
        if (index == std::string::npos) break;
        s.replace(index, 2, "\\n"); // back to "\" + "n"
        index += 2; // length of the string to replace
      }
    }

    std::string s_utf8 = charToUtf8(s.c_str(), utf8); // to wchar_t either from utf8 (win/linux) or ansi (win)

    // halocolor MSB
    // FF: fadeIt, no halo
    // FE: fadeIt, use halocolor
    // 01-FD: no halo
    // 00: use halocolor
    int halocolor_msb = (halocolor_orig & 0xFF000000) >> 24;
    SimpleTextOutW_multi(current_font.get(), vi, frame, real_x, real_y, s_utf8,
      halocolor_msb == 0xFF || halocolor_msb == 0xFE, // fadeIt, special halocolor, when MSB byte is FF or FE
      textcolor, halocolor,
      halocolor_msb == 0x00 || halocolor_msb == 0xFE, // use halocolor when MSB byte is 00 or FE
      align, lsp, chromalocation);
  }

  return frame;
}

AVSValue __cdecl SimpleText::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  check_float_params(args, "Text", { { 2, "x" }, { 3, "y" }, { 7, "size" }, { 13, "font_width" }, { 14, "font_angle" } }, env);
  PClip clip = args[0].AsClip();
  VideoInfo vi = clip->GetVideoInfo();

  const char* text = args[1].AsString();
  const int first_frame = args[4].AsInt(0);
  const int last_frame = args[5].AsInt(vi.num_frames - 1);
  const char* font = args[6].AsString("Terminus"); // Terminus, info_h are embedded
  const int size = int(args[7].AsFloat(18)); // height 12, 14, 16, 18, 20, 24, 28, 32
  const int text_color = args[8].AsInt(0xFFFF00);
  const int halo_color = args[9].AsInt(0);
  // Warning: if x=-1 passed + no align specified: sets bottom center alignment.
  // This is why: SubTitle definition: Can be set to -1 to automatically center the text horizontally or vertically, respectively. 
  // Negative values of x and y not equal to -1 can be used to move subtitles partially off the screen.
  // Contrary to the documentation, y=-1 is not checked at all
  const int align = args[10].AsInt(args[2].AsFloat(0) == -1 ? 2 : 7);
  const int spc = args[11].AsInt(0);
  const bool multiline = args[12].Defined();
  const int lsp = args[12].AsInt(0); // line spacing if multiline
  const int font_width = int(args[13].AsFloat(0) * 8 + 0.5); // n/a
  const int font_angle = int(args[14].AsFloat(0) * 10 + 0.5); // n/a
  const bool interlaced = args[15].AsBool(false); // n/a
  const char* font_filename = args[16].AsString("");
  const bool utf8 = args[17].AsBool(false); // linux: n/a
  const bool bold = args[18].AsBool(false); // valid SubTitle parameter since v3.7.3
  [[maybe_unused]] const bool italic = args[19].AsBool(false); // valid SubTitle parameter since v3.7.3, but in "Text" not implemented
  [[maybe_unused]] const bool noaa = args[20].AsBool(false); // valid SubTitle parameter since v3.7.3, but in "Text" not implemented
  // "placement" at [21], "gdi" at [22] — identical for both "Text" and "Subtitle" no-GDI fallback
  const char* placement_name = args.ArraySize() >= 22 ? args[21].AsString(nullptr) : nullptr;
  [[maybe_unused]] const bool gdi = args.ArraySize() >= 23 ? args[22].AsBool(false) : false; // ignored by SimpleText

  // parameters marked with n/a are ignored; parameter list is currently the same as SubTitle

  if ((align < 1) || (align > 9))
    env->ThrowError("SimpleText: Align values are 1 - 9 mapped to your numeric pad");

  int defx, defy;
  bool x_center = false;
  bool y_center = false;

  switch (align) {
  case 1: case 4: case 7: defx = 8; break;
  case 2: case 5: case 8:
    defx = 0; // n/a if not set later
    x_center = true;
    break;
  case 3: case 6: case 9: defx = clip->GetVideoInfo().width - 8; break;
  default: defx = 8; break;
  }
  switch (align) {
  case 1: case 2: case 3: defy = clip->GetVideoInfo().height - 2; break;
  case 4: case 5: case 6:
    defy = 0; // n/a if not set later
    y_center = true;
    break;
  case 7: case 8: case 9: defy = 0; break;
  default: defy = /*(size + 4) / 8;*/ (size + 1) / 2; break; // no mul 8
  }

  const bool isXdefined = args[2].Defined();
  const bool isYdefined = args[3].Defined();
  // prevent turning exactly given x or y == -1 into 0, use lround instead of int cast. int(-1 + 0.5) --> 0 :(
  const int x = std::lround(args[2].AsDblDef(defx));
  const int y = std::lround(args[3].AsDblDef(defy));

  int real_x = x;
  int real_y = y;

  // center check
  if (!isXdefined && x_center)
    real_x = (clip->GetVideoInfo().width >> 1) /* * 8 */; // no mul 8 like in SubTitle

  if (!isYdefined && y_center)
    real_y = (clip->GetVideoInfo().height >> 1) /* * 8 */; // no mul 8 like in SubTitle

  // `placement`: same syntax, precedence and default as ConvertToYUV4xx's ChromaInPlacement
  // (explicit -> _ChromaLocation -> format default).
  // The bitmap font renderer maps it to its implemented chroma kernels, same table as
  // Overlay/Layer/Subtitle (see DrawString_internal).
  const int ChromaLocation_In = ResolveChromaLocation(clip, placement_name, env);

  return new SimpleText(clip, text, real_x, real_y, first_frame, last_frame, font, size, text_color,
    halo_color, align, spc, multiline, lsp, font_width, font_angle, interlaced, font_filename, utf8, bold, ChromaLocation_In, env);
}



/***********************************
 *******   FilterInfo Filter    ******
 **********************************/

FilterInfo::FilterInfo( PClip _child, const char _fontname[], int _size, int _textcolor, int _halocolor, bool _bold, bool _italic, bool _noaa,
  bool _cpu, int _x, int _y, int _align, bool _gdi, IScriptEnvironment* env)
  : GenericVideoFilter(_child), vii(AdjustVi()), size(_size),
  text_color(vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_textcolor) : _textcolor),
  halo_color(vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_halocolor) : _halocolor),
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  use_gdi(_gdi),
  antialiaser(_gdi ? std::make_unique<Antialiaser>(vi.width, vi.height, _fontname, size,
    vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_textcolor) : _textcolor,
    vi.IsYUV() || vi.IsYUVA() ? RGB2YUV_Rec601(_halocolor) : _halocolor,
    _bold, _italic, _noaa,
    env->GetCPUFlagsEx(), ChromaLocation_e::AVS_CHROMA_CENTER, /* quick */
    0, 0, false) : nullptr),
#else
  use_gdi(false),
#endif
  bold(_bold), italic(_italic), noaa(_noaa),
  cpu(_cpu), x(_x), y(_y), align(_align)
{

  if (!use_gdi) {
    chromaplacement = ChromaLocation_e::AVS_CHROMA_LEFT;
    current_font = GetBitmapFont(size, "Terminus", bold, false, env);
    if (current_font == nullptr) {
      current_font = GetBitmapFont(size, "", bold, false, env);
      if (current_font == nullptr)
        current_font = GetBitmapFont(size, "", !bold, false, env);
    }
  }
}


FilterInfo::~FilterInfo(void)
{
}


const VideoInfo& FilterInfo::AdjustVi()
{
  if ( !vi.HasVideo() ) {
    vi.fps_denominator=1;
    vi.fps_numerator=24;
    vi.height=480;
    vi.num_frames=240;
    vi.pixel_type=VideoInfo::CS_BGR32;
    vi.width=640;
    vi.SetFieldBased(false);
  }
  return child->GetVideoInfo();
}


const char* const t_INT8="Integer 8 bit";
const char* const t_INT16="Integer 16 bit";
const char* const t_INT24="Integer 24 bit";
const char* const t_INT32="Integer 32 bit";
const char* const t_FLOAT32="Float 32 bit";
const char* const t_YES="YES";
const char* const t_NO="NO";
const char* const t_NONE="NONE";
const char* const t_TFF ="Top Field First            ";
const char* const t_BFF ="Bottom Field First         ";
const char* const t_ATFF="Assumed Top Field First    ";
const char* const t_ABFF="Assumed Bottom Field First ";
const char* const t_STFF="Top Field (Separated)      ";
const char* const t_SBFF="Bottom Field (Separated)   ";

static std::string GetCacheInfo(IScriptEnvironment* env)
{
  std::stringstream ss;
  size_t l2_cache_size = env->GetEnvProperty(AEP_CACHESIZE_L2);
  if (l2_cache_size > 0)
    ss << "L2 Cache Size: " << l2_cache_size << " bytes";
  return ss.str();
}

#ifdef INTEL_INTRINSICS
std::string GetCpuMsg(IScriptEnvironment * env, bool avx512)
{
  int64_t flags = env->GetCPUFlagsEx();
  std::stringstream ss;

  if (!avx512) {
#ifndef _M_X64
    // don't display old capabilities when at least AVX is used
    if (!(flags & CPUF_AVX)) {
    //if (flags & CPUF_FPU)
    //  ss << "x87 ";
      if (flags & CPUF_MMX)
        ss << "MMX ";
      if (flags & CPUF_INTEGER_SSE)
        ss << "ISSE ";

      if (flags & CPUF_3DNOW_EXT)
        ss << "3DNOW_EXT";
      else if (flags & CPUF_3DNOW)
        ss << "3DNOW ";
    }

    if (flags & CPUF_SSE)
      ss << "SSE ";
#endif
    if (flags & CPUF_SSE2)
      ss << "SSE2 ";
    if (flags & CPUF_SSE3)
      ss << "SSE3 ";
    if (flags & CPUF_SSSE3)
      ss << "SSSE3 ";
    if (flags & CPUF_SSE4_1)
      ss << "SSE4.1 ";
    if (flags & CPUF_SSE4_2)
      ss << "SSE4.2 ";

    if (flags & CPUF_AVX)
      ss << "AVX ";
    if (flags & CPUF_AVX2)
      ss << "AVX2 ";
    if (flags & CPUF_FMA3)
      ss << "FMA3 ";
    if (flags & CPUF_FMA4)
      ss << "FMA4 ";
    if (flags & CPUF_F16C)
      ss << "F16C ";
  }
  else {

    if (flags & CPUF_AVX512_MASK)
      ss << "AVX512 ";
    // Core AVX-512 Extensions as a distinct flag (F, CD, BW, DQ, VL)
    if (flags & CPUF_AVX512_BASE)
      ss << "BASE (";

    // Base part (F, CD, BW, DQ, VL)
    if (flags & CPUF_AVX512F) ss << "F ";
    if (flags & CPUF_AVX512CD) ss << "CD ";
    if (flags & CPUF_AVX512BW) ss << "BW ";
    if (flags & CPUF_AVX512DQ) ss << "DQ ";
    if (flags & CPUF_AVX512VL) {
      if (flags & CPUF_AVX512_BASE)
        ss << "VL) ";
      else
        ss << "VL ";
    }

    // ICL part as a distinct flag:
    if (flags & CPUF_AVX512_FAST) // Ice Lake/Rocket Lake extensions; usable avx-512
      ss << "FAST (";
    if (flags & CPUF_AVX512VNNI) ss << "VNNI ";
    if (flags & CPUF_AVX512VBMI) ss << "VBMI ";
    if (flags & CPUF_AVX512VBMI2) ss << "VBMI2 ";
    if (flags & CPUF_AVX512BITALG) ss << "BITALG ";
    if (flags & CPUF_AVX512VPOPCNTDQ) {
      if (flags & CPUF_AVX512_FAST)
        ss << "VPOPCNTDQ) ";
      else
        ss << "VPOPCNTDQ ";
    }

    // rest of AVX-512 extensions:
    if (flags & CPUF_AVX512IFMA) ss << "IFMA ";
    if (flags & CPUF_AVX512BF16) ss << "BF16 ";
    if (flags & CPUF_AVX512FP16) ss << "FP16 ";
    if (flags & CPUF_AVX512PF) ss << "PF ";
    if (flags & CPUF_AVX512ER) ss << "ER ";

    // Crypto (VAES, VPCLMULQDQ, GFNI) and deprecated (VP2INTERSECT, 4VNNIW, 4FMAPS) extensions excluded
  }
  return ss.str();
}
#elif defined(ARM64)
// aarch64 ARMv8-A flags
std::string GetCpuMsg(IScriptEnvironment* env)
{
  int64_t flags = env->GetCPUFlagsEx();
  std::stringstream ss;

  // Tier 1: CPUF_ARM_NEON (Baseline)
  if (flags & CPUF_ARM_NEON)
    ss << "NEON ";

  if (flags & CPUF_ARM_DOTPROD)
    ss << "DOTPROD ";

  if (flags & CPUF_ARM_I8MM)
    ss << "I8MM ";

  if (flags & CPUF_ARM_SVE2)
    ss << "SVE2 ";

  if (flags & CPUF_ARM_SVE2_1)
    ss << "SVE2.1 ";

  return ss.str();
}
#else
std::string GetCpuMsg(IScriptEnvironment * env)
{
  std::stringstream ss;

  return ss.str();
}
#endif

bool FilterInfo::GetParity(int n)
{
  return vii.HasVideo() ? child->GetParity(n) : false;
}


PVideoFrame FilterInfo::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame frame = vii.HasVideo() ? child->GetFrame(n, env) : env->NewVideoFrame(vi);

  if ( !vii.HasVideo() ) {
    memset(frame->GetWritePtr(), 0, frame->GetPitch()*frame->GetHeight()); // Blank frame
  }

#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  HDC hdcAntialias = nullptr;
  if (use_gdi) {
    hdcAntialias = antialiaser->GetDC();
    if (!hdcAntialias)
      return frame;
  } else if (current_font == nullptr)
    return frame;
#else
  if (current_font == nullptr)
    return frame;
#endif
    const char* c_space = "Unknown";
    const char* s_type = t_NONE;
    const char* s_parity;
    char text[1024];
    int tlen;
    std::string chn_layout_str;

    if (vii.HasVideo()) {
      c_space = GetPixelTypeName(vii.pixel_type);
      if (*c_space == '\0')
        c_space = "Unknown";
      if (vii.IsFieldBased()) {
        if (child->GetParity(n)) {
          s_parity = t_STFF;
        }
        else {
          s_parity = t_SBFF;
        }
      }
      else {
        if (child->GetParity(n)) {
          s_parity = vii.IsTFF() ? t_ATFF : t_TFF;
        }
        else {
          s_parity = vii.IsBFF() ? t_ABFF : t_BFF;
        }
      }
      uint64_t vLenInMsecs = (uint64_t)(1000.0 * (double)vii.num_frames * (double)vii.fps_denominator / (double)vii.fps_numerator);
      uint64_t cPosInMsecs = (uint64_t)(1000.0 * (double)n * (double)vii.fps_denominator / (double)vii.fps_numerator);

      tlen = snprintf(text, sizeof(text),
        "Frame: %8u of %-8u\n"                                //  28
        "Time: %02" PRIu64 ":%02d:%02d.%03d of %02" PRIu64 ":%02d:%02d.%03d\n"  //  35
        "ColorSpace: %s, BitsPerComponent: %u%s\n"            //  18=13+5, " (float)" for 16 bit float
//        "Bits per component: %2u\n"                           //  22
        "Width:%4u pixels, Height:%4u pixels\n"              //  39
        "Frames per second: %7.4f (%u/%u)\n"                  //  51=31+20
        "FieldBased (Separated) Video: %s\n"                  //  35=32+3
        "Parity: %s\n"                                        //  35=9+26
        "Video Pitch: %5u bytes.\n"                           //  25
        "Has Audio: %s\n"                                     //  15=12+3
//        "123456789012345678901234567890123456789012345678901234567890\n"         // test
, n, vii.num_frames
, (cPosInMsecs / (60 * 60 * 1000)), (int)((cPosInMsecs / (60 * 1000)) % 60), (int)((cPosInMsecs / 1000) % 60), (int)(cPosInMsecs % 1000),
(vLenInMsecs / (60 * 60 * 1000)), (int)((vLenInMsecs / (60 * 1000)) % 60), (int)((vLenInMsecs / 1000) % 60), (int)(vLenInMsecs % 1000)
, c_space
, vii.BitsPerComponent()
, vii.IsFloat16() ? " (float)" : ""
, vii.width, vii.height
, (float)vii.fps_numerator / (float)vii.fps_denominator, vii.fps_numerator, vii.fps_denominator
, vii.IsFieldBased() ? t_YES : t_NO
, s_parity
, frame->GetPitch()
, vii.HasAudio() ? t_YES : t_NO
);
    }
    else {
      tlen = snprintf(text, sizeof(text),
        "Frame: %8u of %-8u\n"
        "Has Video: NO\n"
        "Has Audio: %s\n"
        , n, vi.num_frames
        , vii.HasAudio() ? t_YES : t_NO
      );
    }
    if (vii.HasAudio()) {
      if (vii.SampleType() == SAMPLE_INT8)  s_type = t_INT8;
      else if (vii.SampleType() == SAMPLE_INT16) s_type = t_INT16;
      else if (vii.SampleType() == SAMPLE_INT24) s_type = t_INT24;
      else if (vii.SampleType() == SAMPLE_INT32) s_type = t_INT32;
      else if (vii.SampleType() == SAMPLE_FLOAT) s_type = t_FLOAT32;

      uint64_t aLenInMsecs = static_cast<uint64_t>(1000.0 * (double)vii.num_audio_samples / (double)vii.audio_samples_per_second);
      tlen += snprintf(text + tlen, sizeof(text) - tlen,
        "Audio Channels: %-8u\n"                              //  25
        "Sample Type: %s\n"                                   //  28=14+14
        "Samples Per Second: %5d\n"                           //  26
        "Audio length: %" PRIu64 " samples. %02" PRIu64 ":%02d:%02d.%03d\n"  //  57=37+20
        , vii.AudioChannels()
        , s_type
        , vii.audio_samples_per_second
        , vii.num_audio_samples,
        (aLenInMsecs / (60 * 60 * 1000)), (int)((aLenInMsecs / (60 * 1000)) % 60), (int)((aLenInMsecs / 1000) % 60), (int)(aLenInMsecs % 1000)
      );
      if (vi.IsChannelMaskKnown()) {
        chn_layout_str = channel_layout_to_str(vi.GetChannelMask());
        tlen += snprintf(text + tlen, sizeof(text) - tlen,
          "Channel mask: %s\n", chn_layout_str.c_str());
      }
    }
    else {
      if (cpu) {
        strcpy(text + tlen, "\n");
        tlen += 1;
      }
    }
    if (cpu) {
      // CPU capabilities
      tlen += snprintf(text + tlen, sizeof(text) - tlen,
        "CPU: %s\n"
#ifdef INTEL_INTRINSICS
        , GetCpuMsg(env, false).c_str()
#else
        , GetCpuMsg(env).c_str()
#endif
      );
#ifdef INTEL_INTRINSICS
      // AVX512 flags in new line (too long)
      std::string avx512 = GetCpuMsg(env, true);
      if (avx512.length() > 0) {
        tlen += snprintf(text + tlen, sizeof(text) - tlen,
          "%s\n"
          , avx512.c_str()
        );
      }
#endif
      // Cache size info in new line
      std::string cache_info = GetCacheInfo(env);
      if (cache_info.length() > 0) {
        tlen += snprintf(text + tlen, sizeof(text) - tlen,
          "%s\n",
          cache_info.c_str()
        );
      }
    } // show cpu capabilities

    // Windows GDI: aligns the whole box, its content is kept top left aligned
    // "Text" fixed font mode: individual lines are aligned as well

#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
    if (use_gdi) {
    // So far RECT dimensions were hardcoded: RECT r = { 32, 16, min(3440,vi.width * 8), 900*2 };
    // More flexible way: get text extent
    RECT r;

    // DrawText calculates the extent as plus one line if text ends with an empty \n
    // thus calculation of vertical center and bottom aligned text would be wrong.
    // Cut ending LFs
    while (tlen > 1 && text[tlen - 1] == '\n') {
      text[tlen - 1] = 0;
      tlen--;
    }

    RECT r0 = { 0, 0, 100, 100 };

    // always draw box at top left aligned, we calculate coordinates instead
    // depending on the given alignment
    SetTextAlign(hdcAntialias, TA_TOP | TA_LEFT);
    // calculate box extent without drawing
    DrawText(hdcAntialias, text, -1, &r0, DT_CALCRECT | DT_NOCLIP);

    // correct top left and right bottom of the whole info box
    int real_x = x;
    int real_y = y;
    // align vertical center
    if (align == 4 || align == 5 || align == 6) {
      real_y -= (int)((r0.bottom- r0.top) / 2.0 + 0.5);
    }
    // align vertical bottom
    if (align == 1 || align == 2 || align == 3) {
      real_y -= (r0.bottom - r0.top);
    }
    // align horizontal center
    if (align == 8 || align == 5 || align == 2) {
      real_x -= (int)((r0.right - r0.left) / 2.0 + 0.5);
    }
    // align horizontal right
    if (align == 9 || align == 6 || align == 3) {
      real_x -= (r0.right - r0.left);
    }

    int right = real_x + (int)r0.right;
    int bottom = real_y + (int)r0.bottom;
    // not left aligned: crop to visible right
    if (!(align == 9 || align == 6 || align == 3))
      right = min(right, vi.width * 8 - 1);
    // not bottom aligned: crop to visible bottom
    if (!(align == 1 || align == 2 || align == 3))
      bottom = min(bottom, vi.height * 8 - 1);

    r = { real_x, real_y, right, bottom };

    // NOCLIP: draw lines if they are partially visible
    DrawText(hdcAntialias, text, -1, &r, DT_NOCLIP);
    GdiFlush();

    env->MakeWritable(&frame);
    frame->GetWritePtr(); // Bump sequence_number
    int dst_pitch = frame->GetPitch();
    antialiaser->Apply(vi, &frame, dst_pitch);
  } else {
    env->MakeWritable(&frame);
    frame->GetWritePtr(); // Bump sequence_number

    bool utf8 = false;
    std::string s_utf8 = charToUtf8(text, utf8);
    int lsp = 0;
    SimpleTextOutW_multi(current_font.get(), vi, frame, x, y, s_utf8, false, text_color, halo_color, true, align, lsp, chromaplacement);
  }
#else
    env->MakeWritable(&frame);
    frame->GetWritePtr(); // Bump sequence_number

    // AVS_POSIX: utf8 is always true, here n/a
    bool utf8 = false;
    std::string s_utf8 = charToUtf8(text, utf8);

    int lsp = 0; // line spacing n/a
    SimpleTextOutW_multi(current_font.get(), vi, frame, x, y, s_utf8, false, text_color, halo_color, true, align, lsp, chromaplacement);
#endif
  return frame;
}

AVSValue __cdecl FilterInfo::Create(AVSValue args, void*, IScriptEnvironment* env)
{
    check_float_params(args, "Info", { { 2, "size" }, { 9, "x" }, { 10, "y" } }, env);
    // 0   1      2       3             4         5       6      7       8    9  10    11      12
    // c[font]s[size]f[text_color]i[halo_color]i[bold]b[italic]b[noaa]b[cpu]b[x]f[y]f[align]i[gdi]b
    PClip clip = args[0].AsClip();
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
    const bool gdi = args[12].AsBool(true);
#else
    const bool gdi = false;
#endif
    const char* font = args[1].AsString(gdi ? "Courier New" : "Terminus");
    const int upper_limit = gdi ? -1 : 32;
    int size = gdi ? int(args[2].AsFloat(0) * 8 + 0.5) : int(args[2].AsFloat(0));
    if (!args[2].Defined() || size < 0)
      size = CalcFontSizeForInfo(clip->GetVideoInfo().width, clip->GetVideoInfo().height, size < 0, upper_limit, gdi);
    const int text_color = args[3].AsInt(0xFFFF00);
    const int halo_color = args[4].AsInt(0);
    const bool bold = args[5].AsBool(gdi);
    const bool italic = args[6].AsBool(false);
    const bool noaa = args[7].AsBool(false);
    const bool cpu = args[8].AsBool(true);

    const int align = args[11].AsInt(7); // default top left

    const int info_default_x = 4; // subtitle: 8
    const int PIXEL_MUL_FACTOR = gdi ? 8 : 1;
    // similar to SubTitle
    int defx, defy;
    bool x_center = false;
    bool y_center = false;

    switch (align) {
    case 1: case 4: case 7: defx = 8; break;
    case 2: case 5: case 8:
      defx = 0; // n/a if not set later
      x_center = true;
      break;
    case 3: case 6: case 9: defx = clip->GetVideoInfo().width - info_default_x; break; // subtitle: 8
    default: defx = info_default_x; break;
    }

    switch (align) {
    case 1: case 2: case 3: defy = clip->GetVideoInfo().height - 2; break; // bottom alignment 2 pixel above
    case 4: case 5: case 6:
      defy = 0; // n/a if not set later
      y_center = true;
      break;
    case 7: case 8: case 9: defy = 0; break;
    default: defy = (size + 4) / 8; break;
    }

    const bool isXdefined = args[9].Defined();
    const bool isYdefined = args[10].Defined();

    int x = int(args[9].AsDblDef(defx) * PIXEL_MUL_FACTOR + 0.5);
    int y = int(args[10].AsDblDef(defy) * PIXEL_MUL_FACTOR + 0.5);

    if (!isXdefined && x_center)
      x = (clip->GetVideoInfo().width >> 1) * PIXEL_MUL_FACTOR;

    if (!isYdefined && y_center)
      y = (clip->GetVideoInfo().height >> 1) * PIXEL_MUL_FACTOR;


    if ((align < 1) || (align > 9))
      env->ThrowError("Info: Align values are 1 - 9 mapped to your numeric pad");

    return new FilterInfo(clip, font, size, text_color, halo_color, bold, italic, noaa, cpu, x, y, align, gdi, env);
}



/************************************
 *******    Compare Filter    *******
 ***********************************/

Compare::Compare(PClip _child1, PClip _child2, const char* channels, const char *fname, bool _show_graph, bool _gdi, bool utf8, IScriptEnvironment* env)
  : GenericVideoFilter(_child1),
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  use_gdi(_gdi),
  antialiaser(_gdi ? std::make_unique<Antialiaser>(vi.width, vi.height, "Courier New", 16 * 8,
    (vi.IsYUV() || vi.IsYUVA()) ? 0xD21092 : 0xFFFF00,
    (vi.IsYUV() || vi.IsYUVA()) ? 0x108080 : 0,
    true, false, false,
    env->GetCPUFlagsEx(), ChromaLocation_e::AVS_CHROMA_CENTER, /* quick */
    0, 0, false) : nullptr),
#else
  use_gdi(false),
#endif
  child2(_child2),
  log(nullptr),
  show_graph(_show_graph),
  framecount(0),
  text_color((vi.IsYUV() || vi.IsYUVA()) ? 0xD21092 : 0xFFFF00),
  halo_color((vi.IsYUV() || vi.IsYUVA()) ? 0x108080 : 0)
{
  const VideoInfo& vi2 = child2->GetVideoInfo();
  psnrs = 0;

  if (!vi.IsSameColorspace(vi2))
    env->ThrowError("Compare: Clips are not same colorspace.");

  if (vi.width != vi2.width || vi.height != vi2.height)
    env->ThrowError("Compare: Clips must have same size.");

  if (!(vi.IsRGB24() || vi.IsYUY2() || vi.IsRGB32() || vi.IsPlanar() || vi.IsRGB48() || vi.IsRGB64()))
    env->ThrowError("Compare: Clips have unknown pixel format. RGB24/32/48/64, YUY2 and YUV/RGB Planar supported.");

  pixelsize = vi.ComponentSize();
  bits_per_pixel = vi.BitsPerComponent();

  if (pixelsize == 4 || vi.IsFloat16())
      env->ThrowError("Compare: Float pixel format not supported.");

  if (channels[0] == 0) {
    if (vi.IsRGB())
      channels = "RGB";
    else if (vi.IsY())
      channels = "Y";
    else if (vi.IsYUV() || vi.IsYUVA())
      channels = "YUV";
    else env->ThrowError("Compare: Clips have unknown colorspace. RGB and YUV supported.");
  }

  planar_plane = 0;
  mask = 0;
  mask64 = 0;
  const size_t length = strlen(channels);
  for (size_t i = 0; i < length; i++) {
    if (vi.IsRGB() && !vi.IsPlanar()) {
      switch (channels[i]) {
      case 'b':
      case 'B': mask |= 0x000000ff; mask64 |= 0x000000000000ffffull; break;
      case 'g':
      case 'G': mask |= 0x0000ff00; mask64 |= 0x00000000ffff0000ull; break;
      case 'r':
      case 'R': mask |= 0x00ff0000; mask64 |= 0x0000ffff00000000ull; break;
      case 'a':
      case 'A': mask |= 0xff000000; mask64 |= 0xffff000000000000ull;  if (vi.IsRGB32() || vi.IsRGB64()) break; // else no alpha -> fall thru
      default: env->ThrowError("Compare: invalid channel: %c", channels[i]);
      }
      if (vi.IsRGB24() || vi.IsRGB48()) mask &= 0x00ffffff;   // no alpha channel in RGB24
    } else if (vi.IsPlanar()) {
        if(vi.IsYUV() || vi.IsYUVA()) {
          switch (channels[i]) {
          case 'y':
          case 'Y': mask |= 0xffffffff; planar_plane |= PLANAR_Y; break;
          case 'u':
          case 'U': mask |= 0xffffffff; planar_plane |= PLANAR_U; break;
          case 'v':
          case 'V': mask |= 0xffffffff; planar_plane |= PLANAR_V; break;
          case 'a':
          case 'A': mask |= 0xffffffff; planar_plane |= PLANAR_A; if (vi.IsYUVA()) break;  // else no alpha -> fall thru
          default: env->ThrowError("Compare: invalid channel: %c", channels[i]);
          }
          if (vi.IsY() && ((planar_plane & PLANAR_U) || (planar_plane & PLANAR_V))) {
              env->ThrowError("Compare: invalid channel: %c for greyscale clip", channels[i]);
          }
        } else {
            // planar RGB, planar RGBA
            switch (channels[i]) {
            case 'r':
            case 'R': mask |= 0xffffffff; planar_plane |= PLANAR_R; break;
            case 'g':
            case 'G': mask |= 0xffffffff; planar_plane |= PLANAR_G; break;
            case 'b':
            case 'B': mask |= 0xffffffff; planar_plane |= PLANAR_B; break;
            case 'a':
            case 'A': mask |= 0xffffffff; planar_plane |= PLANAR_A; if (vi.IsPlanarRGBA()) break;  // else no alpha -> fall thru
            default: env->ThrowError("Compare: invalid channel: %c", channels[i]);
            }
        }
    } else {  // YUY2
      switch (channels[i]) {
      case 'y':
      case 'Y': mask |= 0x00ff00ff; break;
      case 'u':
      case 'U': mask |= 0x0000ff00; break;
      case 'v':
      case 'V': mask |= 0xff000000; break;
      default: env->ThrowError("Compare: invalid channel: %c", channels[i]);
      }
    }
  }

  masked_bytes = 0;
  for (uint32_t temp = mask; temp != 0; temp >>=8)
    masked_bytes += (temp & 1);

  if (fname[0] != 0) {
#ifdef AVS_WINDOWS
    log = utf8 ? _wfopen(Utf8ToWideChar(fname).get(), L"wt") : fopen(fname, "wt");
#else
    (void)utf8;
    log = fopen(fname, "wt");
#endif
    if (log) {
      fprintf(log,"Comparing channel(s) %s\n\n",channels);
      fprintf(log,"           Mean               Max    Max             \n");
      fprintf(log,"         Absolute     Mean    Pos.   Neg.            \n");
      fprintf(log," Frame     Dev.       Dev.    Dev.   Dev.  PSNR (dB) \n");
      fprintf(log,"-----------------------------------------------------\n");
    } else
      env->ThrowError("Compare: unable to create file %s", fname);
  } else {
    psnrs = new(std::nothrow) int[vi.num_frames];
    if (psnrs)
      for (int i = 0; i < vi.num_frames; i++)
        psnrs[i] = 0;
  }
  if (!use_gdi) {
    const int size = 16;
    current_font = GetBitmapFont(size, "Terminus", false, false, env);
    chromaplacement = ChromaLocation_e::AVS_CHROMA_LEFT;
    if (current_font == nullptr) {
      current_font = GetBitmapFont(size, "", false, false, env);
      if (current_font == nullptr)
        current_font = GetBitmapFont(size, "", true, false, env);
    }
  }
}


Compare::~Compare()
{
  if (log) {
    fprintf(log,"\n\n\nTotal frames processed: %d\n\n", framecount);
    fprintf(log,"                           Minimum   Average   Maximum\n");
    fprintf(log,"Mean Absolute Deviation: %9.4f %9.4f %9.4f\n", MAD_min, MAD_tot/framecount, MAD_max);
    fprintf(log,"         Mean Deviation: %+9.4f %+9.4f %+9.4f\n", MD_min, MD_tot/framecount, MD_max);
    fprintf(log,"                   PSNR: %9.4f %9.4f %9.4f\n", PSNR_min, PSNR_tot/framecount, PSNR_max);
    double factor = (1 << bits_per_pixel) - 1;
    double PSNR_overall = 10.0 * log10(bytecount_overall * factor * factor / SSD_overall);
    fprintf(log,"           Overall PSNR: %9.4f\n", PSNR_overall);
    fclose(log);
  }
  delete[] psnrs;
}


AVSValue __cdecl Compare::Create(AVSValue args, void*, IScriptEnvironment *env)
{
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  const bool gdi = args[5].AsBool(true);
#else
  const bool gdi = false;
#endif
  return new Compare( args[0].AsClip(),     // clip
            args[1].AsClip(),     // base clip
            args[2].AsString(""),   // channels
            args[3].AsString(""),   // logfile
            args[4].AsBool(true),   // show_graph
            gdi,
            args[6].AsBool(false),  // utf8: logfile name is UTF-8
            env);
}

// d * d as unsigned 32 bit: exact for 16 bit differences (|d| <= 65535), the int multiply overflows above 46340
static AVS_FORCEINLINE uint32_t sqr_u32(int d) { return (uint32_t)d * (uint32_t)d; }

static void compare_planar_c(
    const BYTE * f1ptr, int pitch1,
    const BYTE * f2ptr, int pitch2,
    int rowsize, int height,
    int64_t &SAD_sum, int64_t &SD_sum, int &pos_D,  int &neg_D, double &SSD_sum)
{
    int row_SSD;

    for (int y = 0; y < height; y++) {
        row_SSD = 0;
        for (int x = 0; x < rowsize; x += 1) {
            int p1 = *(f1ptr + x);
            int p2 = *(f2ptr + x);
            int d0 = p1 - p2;
            SD_sum += d0;
            SAD_sum += abs(d0);
            row_SSD += d0 * d0;
            pos_D = max(pos_D, d0);
            neg_D = min(neg_D, d0);
        }
        SSD_sum += row_SSD;
        f1ptr += pitch1;
        f2ptr += pitch2;
    }
}

static void compare_planar_uint16_t_c(
    const BYTE * f1ptr8, int pitch1,
    const BYTE * f2ptr8, int pitch2,
    int rowsize, int height,
    int64_t&SAD_sum, int64_t &SD_sum, int &pos_D,  int &neg_D, double &SSD_sum)
{
    int64_t row_SSD;

    const uint16_t *f1ptr = reinterpret_cast<const uint16_t *>(f1ptr8);
    const uint16_t *f2ptr = reinterpret_cast<const uint16_t *>(f2ptr8);
    pitch1 /= sizeof(uint16_t);
    pitch2 /= sizeof(uint16_t);
    rowsize /= sizeof(uint16_t);


    for (int y = 0; y < height; y++) {
        row_SSD = 0;
        for (int x = 0; x < rowsize; x += 1) {
            int p1 = *(f1ptr + x);
            int p2 = *(f2ptr + x);
            int d0 = p1 - p2;
            SD_sum += d0;
            SAD_sum += abs(d0);
            row_SSD += sqr_u32(d0);
            pos_D = max(pos_D, d0);
            neg_D = min(neg_D, d0);
        }
        SSD_sum += row_SSD;
        f1ptr += pitch1;
        f2ptr += pitch2;
    }
}


// Packed RGB24/32/48/64, YUY2. incr: components per step (3: RGB24/48, 4: others); the component masks
// are 0 or all ones, a masked component gives d=0, which changes no statistics.
// Compile time incr, component-wise loads and row sums in locals: vectorized by GCC and Clang
// (runtime increment and the references updated per pixel kept it scalar).
template<typename pixel_t, int incr>
static void compare_packed_c(const pixel_t(&m)[4],
  const BYTE* f1ptr8, int pitch1,
  const BYTE* f2ptr8, int pitch2,
  int rowsize, int height,
  int64_t& SAD_sum, int64_t& SD_sum, int& pos_D, int& neg_D, double& SSD_sum)
{
  // row SSD: 8 bit int as before; 16 bit: 64 bit sum of the unsigned 32 bit squares
  typedef typename std::conditional<sizeof(pixel_t) == 1, int, int64_t>::type sq_t;
  const pixel_t* f1ptr = reinterpret_cast<const pixel_t*>(f1ptr8);
  const pixel_t* f2ptr = reinterpret_cast<const pixel_t*>(f2ptr8);
  pitch1 /= sizeof(pixel_t);
  pitch2 /= sizeof(pixel_t);
  rowsize /= sizeof(pixel_t);
  const pixel_t m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];

  for (int y = 0; y < height; y++) {
    int64_t row_SD = 0, row_SAD = 0;
    sq_t row_SSD = 0;
    int row_pos = pos_D, row_neg = neg_D;
    for (int x = 0; x < rowsize; x += incr) {
      const int d0 = (f1ptr[x] & m0) - (f2ptr[x] & m0);
      const int d1 = (f1ptr[x + 1] & m1) - (f2ptr[x + 1] & m1);
      const int d2 = (f1ptr[x + 2] & m2) - (f2ptr[x + 2] & m2);
      const int d3 = incr == 4 ? (f1ptr[x + 3] & m3) - (f2ptr[x + 3] & m3) : 0;
      row_SD += d0 + d1 + d2 + d3;
      row_SAD += abs(d0) + abs(d1) + abs(d2) + abs(d3);
      if constexpr (sizeof(pixel_t) == 1)
        row_SSD += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
      else
        row_SSD += (sq_t)sqr_u32(d0) + (sq_t)sqr_u32(d1) + (sq_t)sqr_u32(d2) + (sq_t)sqr_u32(d3);
      row_pos = max(max(max(max(row_pos, d0), d1), d2), d3);
      row_neg = min(min(min(min(row_neg, d0), d1), d2), d3);
    }
    SD_sum += row_SD;
    SAD_sum += row_SAD;
    SSD_sum += row_SSD;
    pos_D = row_pos;
    neg_D = row_neg;
    f1ptr += pitch1;
    f2ptr += pitch2;
  }
}


PVideoFrame __stdcall Compare::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame f1 = child->GetFrame(n, env);
  PVideoFrame f2 = child2->GetFrame(n, env);

  int64_t SD = 0;
  int64_t SAD = 0;
  int pos_D = 0;
  int neg_D = 0;
  double SSD = 0;

  int bytecount = 0;

  const int incr = (vi.IsRGB24() || vi.IsRGB48()) ? 3 : 4;

  if (vi.IsRGB24() || vi.IsYUY2() || vi.IsRGB32() || vi.IsRGB48() || vi.IsRGB64()) {

    const BYTE* f1ptr = f1->GetReadPtr();
    const BYTE* f2ptr = f2->GetReadPtr();
    const int pitch1 = f1->GetPitch();
    const int pitch2 = f2->GetPitch();
    const int rowsize = f1->GetRowSize();
    const int height = f1->GetHeight();

    // Use incr instead of fixed 4, since RGB24/RGB48 has only 3 components.
    bytecount = (rowsize / pixelsize) * height * masked_bytes / incr;
#ifdef INTEL_INTRINSICS

    if (((vi.IsRGB32() && (rowsize % 16 == 0)) || (vi.IsRGB24() && (rowsize % 12 == 0)) || (vi.IsYUY2() && (rowsize % 16 == 0))) &&
      (pixelsize == 1) && (env->GetCPUFlags() & CPUF_SSE2)) // only for uint8_t (pixelsize==1), todo
    {

      compare_sse2(mask, incr, f1ptr, pitch1, f2ptr, pitch2, rowsize, height, SAD, SD, pos_D, neg_D, SSD);
    }
    else
#ifdef X86_32
      if (((vi.IsRGB32() && (rowsize % 8 == 0)) || (vi.IsRGB24() && (rowsize % 6 == 0)) || (vi.IsYUY2() && (rowsize % 8 == 0))) &&
        (pixelsize == 1) && (env->GetCPUFlags() & CPUF_INTEGER_SSE)) // only for uint8_t (pixelsize==1), todo
      {
        compare_isse(mask, incr, f1ptr, pitch1, f2ptr, pitch2, rowsize, height, SAD, SD, pos_D, neg_D, SSD);
      }
      else
#endif
#endif
      {

        if (pixelsize == 1) {
          const uint8_t m[4] = { (uint8_t)mask, (uint8_t)(mask >> 8), (uint8_t)(mask >> 16), (uint8_t)(mask >> 24) };
          if (incr == 3)
            compare_packed_c<uint8_t, 3>(m, f1ptr, pitch1, f2ptr, pitch2, rowsize, height, SAD, SD, pos_D, neg_D, SSD);
          else
            compare_packed_c<uint8_t, 4>(m, f1ptr, pitch1, f2ptr, pitch2, rowsize, height, SAD, SD, pos_D, neg_D, SSD);
        }
        else {
          const uint16_t m[4] = { (uint16_t)mask64, (uint16_t)(mask64 >> 16), (uint16_t)(mask64 >> 32), (uint16_t)(mask64 >> 48) };
          if (incr == 3)
            compare_packed_c<uint16_t, 3>(m, f1ptr, pitch1, f2ptr, pitch2, rowsize, height, SAD, SD, pos_D, neg_D, SSD);
          else
            compare_packed_c<uint16_t, 4>(m, f1ptr, pitch1, f2ptr, pitch2, rowsize, height, SAD, SD, pos_D, neg_D, SSD);
        }
      }
  }
  else { // Planar

    int planes_y[4] = { PLANAR_Y, PLANAR_U, PLANAR_V, PLANAR_A };
    int planes_r[4] = { PLANAR_G, PLANAR_B, PLANAR_R, PLANAR_A };
    int* planes = (vi.IsYUV() || vi.IsYUVA()) ? planes_y : planes_r;
    for (int p = 0; p < 4; p++) {
      const int plane = planes[p];

      if (planar_plane & plane) {

        const BYTE* f1ptr = f1->GetReadPtr(plane);
        const BYTE* f2ptr = f2->GetReadPtr(plane);
        const int pitch1 = f1->GetPitch(plane);
        const int pitch2 = f2->GetPitch(plane);
        const int rowsize = f1->GetRowSize(plane);
        const int height = f1->GetHeight(plane);

        bytecount += (rowsize / pixelsize) * height;
#ifdef INTEL_INTRINSICS

        if ((pixelsize == 1) && (rowsize % 16 == 0) && (env->GetCPUFlags() & CPUF_SSE2))
        {
          compare_sse2(mask, incr, f1ptr, pitch1, f2ptr, pitch2, rowsize, height, SAD, SD, pos_D, neg_D, SSD);
        }
        else
#ifdef X86_32
          if ((pixelsize == 1) && (rowsize % 8 == 0) && (env->GetCPUFlags() & CPUF_INTEGER_SSE))
          {
            compare_isse(mask, incr, f1ptr, pitch1, f2ptr, pitch2, rowsize, height, SAD, SD, pos_D, neg_D, SSD);
          }
          else
#endif
#endif
          {

            if (pixelsize == 1)
              compare_planar_c(f1ptr, pitch1, f2ptr, pitch2, rowsize, height, SAD, SD, pos_D, neg_D, SSD);
            else
              compare_planar_uint16_t_c(f1ptr, pitch1, f2ptr, pitch2, rowsize, height, SAD, SD, pos_D, neg_D, SSD);
          }
      }
    }
  }

  double MAD = (double)SAD / bytecount;
  double MD = (double)SD / bytecount;
  if (SSD == 0.0) SSD = 1.0;
  const int max_pixel_value = (1 << bits_per_pixel) - 1;
  double factor = (double)(max_pixel_value);
  double PSNR = 10.0 * log10(bytecount * factor * factor / SSD);

  // the frames and their differences above are per call; the totals, log, text and graph below are shared
  std::lock_guard<std::mutex> lock(compare_mutex);
  framecount++;
  if (framecount == 1) {
    MAD_min = MAD_tot = MAD_max = MAD;
    MD_min = MD_tot = MD_max = MD;
    PSNR_min = PSNR_tot = PSNR_max = PSNR;
    bytecount_overall = double(bytecount);
    SSD_overall = SSD;
  } else {
    MAD_min = min(MAD_min, MAD);
    MAD_tot += MAD;
    MAD_max = max(MAD_max, MAD);
    MD_min = min(MD_min, MD);
    MD_tot += MD;
    MD_max = max(MD_max, MD);
    PSNR_min = min(PSNR_min, PSNR);
    PSNR_tot += PSNR;
    PSNR_max = max(PSNR_max, PSNR);
    bytecount_overall += double(bytecount);
    SSD_overall += SSD;
  }

  if (log) {
    if (pixelsize == 1)
      fprintf(log,"%6u  %8.4f  %+9.4f  %3d    %3d    %8.4f\n", (unsigned int)n, MAD, MD, pos_D, neg_D, PSNR);
    else
      fprintf(log,"%6u  %11.4f  %+12.4f  %7d    %7d    %8.4f\n", (unsigned int)n, MAD, MD, pos_D, neg_D, PSNR);
  } else {
    env->MakeWritable(&f1);
    BYTE* dstp = f1->GetWritePtr();
    int dst_pitch = f1->GetPitch();

#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
    HDC hdc = nullptr;
    if (use_gdi)
      hdc = antialiaser->GetDC();
    if (use_gdi ? hdc != nullptr : current_font != nullptr)
#else
    if (current_font != nullptr)
#endif
    {
        char text[600];
        double PSNR_overall = 10.0 * log10(bytecount_overall * factor * factor / SSD_overall);
        if (pixelsize == 1)
            snprintf(text, sizeof(text),
                "       Frame:  %-8u(   min  /   avg  /   max  )\n"
                "Mean Abs Dev:%8.4f  (%7.3f /%7.3f /%7.3f )\n"
                "    Mean Dev:%+8.4f  (%+7.3f /%+7.3f /%+7.3f )\n"
                " Max Pos Dev:%4d  \n"
                " Max Neg Dev:%4d  \n"
                "        PSNR:%6.2f dB ( %6.2f / %6.2f / %6.2f )\n"
                "Overall PSNR:%6.2f dB\n",
                n,
                MAD, MAD_min, MAD_tot / framecount, MD_max,
                MD, MD_min, MD_tot / framecount, MD_max,
                pos_D,
                neg_D,
                PSNR, PSNR_min, PSNR_tot / framecount, PSNR_max,
                PSNR_overall
            );
        else
            snprintf(text, sizeof(text),
                "       Frame:  %-8u   (     min   /     avg   /     max   )\n"
                "Mean Abs Dev:%11.4f  (%10.3f /%10.3f /%10.3f )\n"
                "    Mean Dev:%+11.4f  (%+10.3f /%+10.3f /%+10.3f )\n"
                " Max Pos Dev:%7d  \n"
                " Max Neg Dev:%7d  \n"
                "        PSNR:%6.2f dB    (   %6.2f  /   %6.2f  /   %6.2f  )\n"
                "Overall PSNR:%6.2f dB\n",
                n,
                MAD, MAD_min, MAD_tot / framecount, MD_max,
                MD, MD_min, MD_tot / framecount, MD_max,
                pos_D,
                neg_D,
                PSNR, PSNR_min, PSNR_tot / framecount, PSNR_max,
                PSNR_overall
            );
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
        if (use_gdi) {
          RECT r = { 32, 16, min((51+(pixelsize==1 ? 0: 12))*67, vi.width * 8), 768 + 128 }; // orig: 3440: 51*67, not enough for 16 bit data
          DrawText(hdc, text, -1, &r, 0);
          GdiFlush();
          antialiaser->Apply(vi, &f1, dst_pitch);
        } else {
          bool utf8 = true;
          auto s_utf8 = charToUtf8(text, utf8);
          SimpleTextOutW_multi(current_font.get(), vi, f1, 2, 1, s_utf8, true, text_color, halo_color, false, 0 /* no align */, 0 /*lsp*/, chromaplacement);
        }
#else
        bool utf8 = true;
        auto s_utf8 = charToUtf8(text, utf8);
        SimpleTextOutW_multi(current_font.get(), vi, f1, 2, 1, s_utf8, true, text_color, halo_color, false, 0 /* no align */, 0 /*lsp*/, chromaplacement);
#endif
    }

    if (show_graph) {
      // original idea by Marc_FD
      // PF remark: show-graph (and file logging) is not for multitask
      // psnrs array is instance specific
      psnrs[n] = min((int)(PSNR + 0.5), 100);
      if (vi.height > 196) {
        if (vi.IsYUY2()) {
          dstp += (vi.height - 1) * dst_pitch;
          for (int y = 0; y <= 100; y++) {
            for (int x = max(0, vi.width - n - 1); x < vi.width; x++) {
              if (y <= psnrs[n - vi.width + 1 + x]) {
                if (y <= psnrs[n - vi.width + 1 + x] - 2) {
                  dstp[x << 1] = 16;                // Y
                  dstp[((x & -1) << 1) + 1] = 0x80; // U
                  dstp[((x & -1) << 1) + 3] = 0x80; // V
                } else {
                  dstp[x << 1] = 235;               // Y
                  dstp[((x & -1) << 1) + 1] = 0x80; // U
                  dstp[((x & -1) << 1) + 3] = 0x80; // V
                }
              }
            } // for x
            dstp -= dst_pitch;
          } // for y
        }
    else if (vi.IsPlanar()) {
            if (vi.IsPlanarRGB() || vi.IsPlanarRGBA())
            {
                BYTE* dstp_RGBP[3] = { f1->GetWritePtr(PLANAR_G), f1->GetWritePtr(PLANAR_B),f1->GetWritePtr(PLANAR_R) };
                int dst_pitch_RGBP[3] = { f1->GetPitch(PLANAR_G), f1->GetPitch(PLANAR_B), f1->GetPitch(PLANAR_R) };

                dstp_RGBP[0] += (vi.height - 1) * dst_pitch_RGBP[0];
                dstp_RGBP[1] += (vi.height - 1) * dst_pitch_RGBP[1];
                dstp_RGBP[2] += (vi.height - 1) * dst_pitch_RGBP[2];
                for (int y = 0; y <= 100; y++) {
                    for (int x = max(0, vi.width - n - 1); x < vi.width; x++) {
                        if (y <= psnrs[n - vi.width + 1 + x]) {
                            if (y <= psnrs[n - vi.width + 1 + x] - 2) {
                                if(pixelsize==1) {
                                    dstp_RGBP[0][x] = 0;
                                    dstp_RGBP[1][x] = 0;
                                    dstp_RGBP[2][x] = 0;
                                } else {
                                    reinterpret_cast<uint16_t *>(dstp_RGBP[0])[x] = 0;
                                    reinterpret_cast<uint16_t *>(dstp_RGBP[1])[x] = 0;
                                    reinterpret_cast<uint16_t *>(dstp_RGBP[2])[x] = 0;
                                }
                            } else {
                                if(pixelsize==1) {
                                    dstp_RGBP[0][x] = 0xFF;
                                    dstp_RGBP[1][x] = 0xFF;
                                    dstp_RGBP[2][x] = 0xFF;
                                } else {
                                    reinterpret_cast<uint16_t *>(dstp_RGBP[0])[x] = max_pixel_value;
                                    reinterpret_cast<uint16_t *>(dstp_RGBP[1])[x] = max_pixel_value;
                                    reinterpret_cast<uint16_t *>(dstp_RGBP[2])[x] = max_pixel_value;
                                }
                            }
                        }
                    } // for x
                    dstp_RGBP[0] -= dst_pitch_RGBP[0];
                    dstp_RGBP[1] -= dst_pitch_RGBP[1];
                    dstp_RGBP[2] -= dst_pitch_RGBP[2];
                }
            } else {
                // planar YUV
                dstp += (vi.height - 1) * dst_pitch;
                const int black = 16 << (bits_per_pixel - 8);
                const int white = 235 << (bits_per_pixel - 8);
                for (int y = 0; y <= 100; y++) {
                    for (int x = max(0, vi.width - n - 1); x < vi.width; x++) {
                        if (y <= psnrs[n - vi.width + 1 + x]) {
                            if (y <= psnrs[n - vi.width + 1 + x] - 2) {
                                if(pixelsize==1)
                                    dstp[x] = 16; // Y
                                else
                                    reinterpret_cast<uint16_t *>(dstp)[x] = black; // Y
                            } else {
                                if(pixelsize==1)
                                    dstp[x] = 235; // Y
                                else
                                    reinterpret_cast<uint16_t *>(dstp)[x] = white; // Y
                            }
                        }
                    } // for x
                    dstp -= dst_pitch;
            }
          } // for y
        } else {  // packed RGB 8 or 16 bits
          for (int y = 0; y <= 100; y++) {
            for (int x = max(0, vi.width - n - 1); x < vi.width; x++) {
              if (y <= psnrs[n - vi.width + 1 + x]) {
                const int xx = x * incr;
                if (y <= psnrs[n - vi.width + 1 + x] -2) {
                    if(pixelsize==1) {
                      dstp[xx] = 0x00;        // B
                      dstp[xx + 1] = 0x00;    // G
                      dstp[xx + 2] = 0x00;    // R
                    }
                    else {
                      reinterpret_cast<uint16_t *>(dstp)[xx] = 0x00;        // B
                      reinterpret_cast<uint16_t *>(dstp)[xx + 1] = 0x00;    // G
                      reinterpret_cast<uint16_t *>(dstp)[xx + 2] = 0x00;    // R
                    }
                } else {
                    if(pixelsize==1) {
                        dstp[xx] = 0xFF;        // B
                        dstp[xx + 1] = 0xFF;    // G
                        dstp[xx + 2] = 0xFF;    // R
                    }
                    else {
                        reinterpret_cast<uint16_t *>(dstp)[xx] = 0xFFFF;        // B
                        reinterpret_cast<uint16_t *>(dstp)[xx + 1] = 0xFFFF;    // G
                        reinterpret_cast<uint16_t *>(dstp)[xx + 2] = 0xFFFF;    // R
                    }
                }
              }
            } // for x
            dstp += dst_pitch;
          } // for y
        } // RGB
      } // height > 100
    } // show_graph
  } // no logfile

  return f1;
}











/************************************
 *******   Helper Functions    ******
 ***********************************/
#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
bool GetTextBoundingBox(const char* text, const char* fontname, int size, bool bold,
  bool italic, int align, int* width, int* height, bool utf8)
{
  HFONT hfont = LoadFont(fontname, size, bold, italic);
  if (hfont == NULL)
    return false;
  HDC hdc = GetDC(NULL);
  if (hdc == NULL)
    return false;
  HFONT hfontDefault = (HFONT)SelectObject(hdc, hfont);
  int old_map_mode = SetMapMode(hdc, MM_TEXT);
  UINT old_text_align = SetTextAlign(hdc, align);

  // Initialize width and height with base value (8 GDI units)
  *height = 8;
  *width = 8;

  bool success = true;
  const char* current_text_ptr = text;

  // Handle empty string case immediately
  if (text == nullptr || *text == '\0') {
    // Already initialized to 8, so nothing more to do for empty text
  }
  else {
    // Loop through lines

    while (*current_text_ptr != '\0')
    {
      // Find the end of the current line segment (first CR or LF)
      const char* line_end_ptr = current_text_ptr;
      while (*line_end_ptr != '\0' && *line_end_ptr != '\r' && *line_end_ptr != '\n') {
        line_end_ptr++;
      }

      const char* next_segment_start;
      std::unique_ptr<wchar_t[]> wide_line; // Used for converting a substring
      std::string temp_line;

      if (*line_end_ptr != '\0') // Found a line break character
      {
        // Extract the current line segment
        temp_line.assign(current_text_ptr, (size_t)(line_end_ptr - current_text_ptr));
        wide_line = utf8 ? Utf8ToWideChar(temp_line.c_str()) : AnsiToWideChar(temp_line.c_str());

        // Advance pointer past the line break(s)
        next_segment_start = line_end_ptr;
        if (*next_segment_start == '\r' && *(next_segment_start + 1) == '\n') {
          next_segment_start += 2;
        }
        else {
          next_segment_start += 1;
        }
      }
      else // End of string
      {
        // Process the rest of the string as the last line
        wide_line = utf8 ? Utf8ToWideChar(current_text_ptr) : AnsiToWideChar(current_text_ptr);
        next_segment_start = current_text_ptr + strlen(current_text_ptr);
      }

      if (!wide_line) {
        success = false;
        break;
      }

      RECT r = { 0, 0, 0, 0 };
      // Use DrawTextW for wide characters with DT_CALCRECT and DT_SINGLELINE
      success = (DrawTextW(hdc, wide_line.get(), (int)(wcslen(wide_line.get())), &r, DT_CALCRECT | DT_NOPREFIX | DT_SINGLELINE) != 0);

      if (!success)
        break;

      // +8 GDI units to the right side (width) as well
      *width = std::max(*width, (int)r.right + 8); // Update max width encountered
      *height += r.bottom;                     // Add this line's height

      if (*next_segment_start != '\0')
        current_text_ptr = next_segment_start;// Move past the newline character
      else
        break; // No more newlines, end of text
    }
  }

  // Clean up GDI objects
  SetTextAlign(hdc, old_text_align);
  SetMapMode(hdc, old_map_mode);
  SelectObject(hdc, hfontDefault);
  DeleteObject(hfont);
  ReleaseDC(NULL, hdc);

  return success;
}
#endif

bool GetTextBoundingBoxFixed(const char* text, const char* fontname, int size, bool bold,
  bool italic, int align, int& width, int& height, bool utf8, IScriptEnvironment* env)
{
  std::shared_ptr<const BitmapFont> current_font;
  /*
  if (*font_filename) {
    // external font file
    const bool debugSave = false;
    current_font = GetBitmapFont(0, font_filename, false, debugSave, env); // 0: size n/a
    if (current_font == nullptr)
      env->ThrowError("SimpleText: file %s not found or unknown file format", font_filename);
  }
  else
  */
  {
    // internal font
    if (fontname) {
      current_font = GetBitmapFont(size, fontname, bold, false, env); // 12, "Terminus"
      if (current_font == nullptr)
        return false; // ("internal font name %s in size %d not found", fontname, size
    }
    else {
      // size
      current_font = GetBitmapFont(size, "", bold, false, env); // 12, ""
      if (current_font == nullptr)
        return false; // "fixed font size %d not found", size
    }
  }

  size_t max_width = 1;
  height = 1;

  // make list governed by LF separator
  std::string temp;
  std::stringstream ss(text);
  while (std::getline(ss, temp, '\n')) {
    // does not recognize combined unicode sequences, 
    // e.g. U: is len=2 and not len=1 like Ü

    // We no longer assume fixed width for all chars in BDF, must calculate width by adding each characters' real width
    // max_width = std::max(max_width, real_len * current_font->global_bbx.width);
    // cannot do simple len * FONT_WIDTH, because characters can have different widths

    std::string s_utf8 = charToUtf8(temp.c_str(), utf8);
    // map an utf8 string to a sequence of character map indexes
    auto s_remapped = current_font->remap(s_utf8); // array of font table indexes
    size_t total_width = 0;
    for (int i = 0; i < (int)s_remapped.size(); i++) {
      // bbx_array is the array of bounding boxes for each character
      // s[i] is the index to the fontbitmap array
      total_width += current_font->bbx_array[s_remapped[i]].width;
    }
    max_width = std::max(max_width, total_width);
    height += current_font->global_bbx.height;
  }

  width = (int)max_width;

  return true;
}

// old ApplyMessage with an extra utf8 parameter
void ApplyMessageEx(PVideoFrame* frame, const VideoInfo& vi, const char* message, int size,
  int textcolor, int halocolor, int bgcolor, bool utf8, IScriptEnvironment* env)
{
  AVS_UNUSED(bgcolor);
  if (vi.IsYUV() || vi.IsYUVA()) {
    textcolor = RGB2YUV_Rec601(textcolor);
    halocolor = RGB2YUV_Rec601(halocolor);
  }

  const bool bold = true;
  const bool italic = false;
  const bool noaa = false;

  int chromaplacement;

  // SD: Up to 720x576 (PAL/NTSC standard definition)
  if (vi.width <= 720 || vi.height <= 576) {
    chromaplacement = ChromaLocation_e::AVS_CHROMA_CENTER;
  }
  // HD: Up to 1920x1080 (Full HD)
  else if (vi.width <= 1920 || vi.height <= 1080) {
    chromaplacement = ChromaLocation_e::AVS_CHROMA_LEFT;
  }
  // UHD / 4K and above
  else {
    chromaplacement = ChromaLocation_e::AVS_CHROMA_TOP_LEFT;
  }

#if defined(AVS_WINDOWS) && !defined(NO_WIN_GDI)
  const int64_t cpuFlags = env->GetCPUFlagsEx();
  Antialiaser antialiaser(vi.width, vi.height, "Arial", size, textcolor, halocolor, bold, italic, noaa, cpuFlags, chromaplacement);
  HDC hdcAntialias = antialiaser.GetDC();
  if (hdcAntialias)
  {
    RECT r = { 4 * 8, 4 * 8, vi.width * 8, vi.height * 8 };

    auto utf8Message = utf8 ? Utf8ToWideChar(message) : AnsiToWideChar(message);
    DrawTextW(hdcAntialias, utf8Message.get(), (int)wcslen(utf8Message.get()), &r, DT_NOPREFIX | DT_CENTER);

    GdiFlush();
    antialiaser.Apply(vi, frame, (*frame)->GetPitch());
  }
#else
  std::shared_ptr<const BitmapFont> current_font;

  size = size / 8; // size comes in GDI units (*8)

  // internal font
  current_font = GetBitmapFont(size, "Terminus", bold, false, env);
  if (current_font == nullptr)
  {
    // size
    current_font = GetBitmapFont(size, "", bold, false, env);
    if (current_font == nullptr)
      current_font = GetBitmapFont(size, "", !bold, false, env);
    if (current_font == nullptr)
      return;
  }

  // AVS_POSIX: utf8 is always true
  std::string s_utf8 = charToUtf8(message, utf8);

  int align = 7;
  int lsp = 0;
  int x = 4;
  int y = 4;

  SimpleTextOutW_multi(current_font.get(), vi, *frame, x, y, s_utf8, false, textcolor, halocolor, true, align, lsp, chromaplacement);

#endif
}

void ApplyMessage(PVideoFrame* frame, const VideoInfo& vi, const char* message, int size,
  int textcolor, int halocolor, int bgcolor, IScriptEnvironment* env) {
  // Simply call ApplyMessageEx with utf8=false
  ApplyMessageEx(frame, vi, message, size, textcolor, halocolor, bgcolor, false /*utf8*/, env);
}

