// Avisynth v2.5.  Copyright 2002-2009 Ben Rudiak-Gould et al.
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


#include <avisynth.h>
#ifdef AVS_WINDOWS
#include <avs/win.h>
#else
#include <avs/posix.h>
#endif 

#include "convert_matrix.h"
#include "convert_helper.h"
#include "../core/internal.h" // GetBitsArg

#include <cstring>
#include <unordered_map>
#include <iostream>
#include <vector>
#include <sstream>

// Out of line on purpose, see the comment at the struct in convert_helper.h: this TU is compiled with the
// baseline ISA, so no AVX2 copy of the constructor can be chosen by the linker for a generic caller.
bits_conv_constants::bits_conv_constants() noexcept :
  src_offset(0.0f),
  src_offset_i(0),
  mul_factor(1.0f),
  dst_offset(0.0f),
  src_span(1.0f),
  dst_span(1.0f)
{
}

const std::vector<std::pair<const char*, ColorRange_Compat_e>> g_range_table{
    { "limited", AVS_COLORRANGE_LIMITED },
    { "full",    AVS_COLORRANGE_FULL },
    { "l",       AVS_COLORRANGE_LIMITED },
    { "f",       AVS_COLORRANGE_FULL },
};

const std::vector<std::pair<const char*, ChromaLocation_e>> g_chromaloc_table{
    { "left",        AVS_CHROMA_LEFT },
    { "center",      AVS_CHROMA_CENTER },
    { "top_left",    AVS_CHROMA_TOP_LEFT },
    { "top",         AVS_CHROMA_TOP }, // not used in Avisynth
    { "bottom_left", AVS_CHROMA_BOTTOM_LEFT }, // not used in Avisynth
    { "bottom",      AVS_CHROMA_BOTTOM }, // not used in Avisynth
    { "dv",          AVS_CHROMA_DV }, // Special to Avisynth
    // compatibility
    { "mpeg1",       AVS_CHROMA_CENTER },
    { "mpeg2",       AVS_CHROMA_LEFT },
    { "jpeg",        AVS_CHROMA_CENTER },
};

// unlike Avisynth conventions, the strings do not contain hints on full or limited range
// e.g. PC.709 or Rec709
const std::vector<std::pair<const char*, Matrix_e>> g_matrix_table{
    { "rgb",         AVS_MATRIX_RGB },
    { "709",         AVS_MATRIX_BT709 },
    { "unspec",      AVS_MATRIX_UNSPECIFIED },
    { "170m",        AVS_MATRIX_ST170_M },
    { "240m",        AVS_MATRIX_ST240_M },
    { "470bg",       AVS_MATRIX_BT470_BG },
    { "fcc",         AVS_MATRIX_BT470_M },
    { "470m",        AVS_MATRIX_BT470_M }, // as of 20211111 name is an add-on in Avisynth+
    { "ycgco",       AVS_MATRIX_YCGCO },
    { "2020ncl",     AVS_MATRIX_BT2020_NCL },
    { "2020cl",      AVS_MATRIX_BT2020_CL },
    { "chromacl",    AVS_MATRIX_CHROMATICITY_DERIVED_CL },
    { "chromancl",   AVS_MATRIX_CHROMATICITY_DERIVED_NCL },
    { "ictcp",       AVS_MATRIX_ICTCP },
    // compatibility
    { "601",         AVS_MATRIX_BT470_BG },
    { "2020",        AVS_MATRIX_BT2020_NCL },
};

// old Avisynth "matrix" parameter strings
const std::vector<std::pair<const char*, Old_Avs_Matrix_e>> g_old_avs_matrix_table{
    { "rec601",      AVS_OLD_MATRIX_Rec601 },
    { "rec709",      AVS_OLD_MATRIX_Rec709 },
    { "pc.601",      AVS_OLD_MATRIX_PC_601 },
    { "pc.709",      AVS_OLD_MATRIX_PC_709 },
    { "pc601",       AVS_OLD_MATRIX_PC_601 },
    { "pc709",       AVS_OLD_MATRIX_PC_709 },
    { "average",     AVS_OLD_MATRIX_AVERAGE },
    { "rec2020",     AVS_OLD_MATRIX_Rec2020 },
    { "pc.2020",     AVS_OLD_MATRIX_PC_2020 },
    { "pc2020",      AVS_OLD_MATRIX_PC_2020 }
};

// not used in Avisynth (yet)
const std::vector<std::pair<const char*, Transfer_e>> g_transfer_table{
    { "709",     AVS_TRANSFER_BT709 },
    { "unspec",  AVS_TRANSFER_UNSPECIFIED },
    { "601",     AVS_TRANSFER_BT601 },
    { "linear",  AVS_TRANSFER_LINEAR },
    { "2020_10", AVS_TRANSFER_BT2020_10 },
    { "2020_12", AVS_TRANSFER_BT2020_12 },
    { "240m",    AVS_TRANSFER_ST240_M },
    { "470m",    AVS_TRANSFER_BT470_M },
    { "470bg",   AVS_TRANSFER_BT470_BG },
    { "log100",  AVS_TRANSFER_LOG_100 },
    { "log316",  AVS_TRANSFER_LOG_316 },
    { "st2084",  AVS_TRANSFER_ST2084 },
    { "std-b67", AVS_TRANSFER_ARIB_B67 },
    { "srgb",    AVS_TRANSFER_IEC_61966_2_1 },
    { "xvycc",   AVS_TRANSFER_IEC_61966_2_4 },
};

// not used in Avisynth (yet)
const std::vector<std::pair<const char*, Primaries_e>> g_primaries_table{
    { "709",       AVS_PRIMARIES_BT709 },
    { "unspec",    AVS_PRIMARIES_UNSPECIFIED },
    { "170m",      AVS_PRIMARIES_ST170_M },
    { "240m",      AVS_PRIMARIES_ST240_M },
    { "470m",      AVS_PRIMARIES_BT470_M },
    { "470bg",     AVS_PRIMARIES_BT470_BG },
    { "film",      AVS_PRIMARIES_FILM },
    { "2020",      AVS_PRIMARIES_BT2020 },
    { "st428",     AVS_PRIMARIES_ST428 },
    { "xyz",       AVS_PRIMARIES_ST428 },
    { "st431-2",   AVS_PRIMARIES_ST431_2 },
    { "st432-1",   AVS_PRIMARIES_ST432_1 },
    { "ebu3213-e", AVS_PRIMARIES_EBU3213_E },
};

// -1: null input or empty string
// -2: not found
// table index otherwise
template<class T>
auto lookup_table(const std::vector<std::pair<const char *, T>>& table, const char* key) {
  if (key == nullptr) return -1;
  if (*key == 0) return -1;
  auto it = std::find_if(table.begin(), table.end(),
    [&key](const auto& element) { return !lstrcmpi(element.first, key); });
  return it != std::end(table) ? it->second : -2;
}

bool getPrimaries(const char* primaries_name, IScriptEnvironment* env, int& _Primaries) {
  auto index = lookup_table<Primaries_e>(g_primaries_table, primaries_name);
  if (index >= 0) {
    _Primaries = index;
    return true;
  }

  if (index == -2) // not found
    env->ThrowError("Convert: Unknown Primaries");

  // empty
  return false;
}

static bool getMatrix(const char* matrix_name, IScriptEnvironment* env, int& _Matrix) {
  auto index = lookup_table<Matrix_e>(g_matrix_table, matrix_name);
  if (index >= 0) {
    _Matrix = index;
    return true;
  }

  if (index == -2) // not found
    env->ThrowError("Convert: Unknown matrix");

  // empty
  return false;
}

static bool getChromaLocation(const char* chromaloc_name, IScriptEnvironment* env, int& _ChromaLocation) {
  auto index = lookup_table<ChromaLocation_e>(g_chromaloc_table, chromaloc_name);
  if (index >= 0) {
    _ChromaLocation = index;
    return true;
  }

  if (index == -2) // not found
    env->ThrowError("Unknown chroma placement");

  // empty
  return false;
}

bool getColorRange(const char* color_range_name, IScriptEnvironment* env, int& _ColorRange) {
  auto color_range_enum = lookup_table<ColorRange_Compat_e>(g_range_table, color_range_name);
  if (color_range_enum >= 0) {
    _ColorRange = color_range_enum;
    return true;
  }

  if (color_range_enum == -2) // not found
    env->ThrowError("Convert: Unknown color range, must be 'auto', 'full', 'f', 'limited' or 'l'");
  
  // empty
  return false;

}

// Converts old-style Avisynth matrix to separated _Matrix and _ColorRange values
// if not found or empty, returns false, does not throw exception.
// _ColorRange for matrix generation
// _ColorRange_Out for desired output range, can be set even to nothing for PC.xxx matrices 
static bool getOldMatrix(const char* matrix_name, int &_Matrix, int &_ColorRange) {
  auto old_matrix_enum = lookup_table<Old_Avs_Matrix_e>(g_old_avs_matrix_table, matrix_name);
  if (old_matrix_enum < 0)
    return false; // not found or empty

  switch (old_matrix_enum) {
  case Old_Avs_Matrix_e::AVS_OLD_MATRIX_Rec601:
    _Matrix = Matrix_e::AVS_MATRIX_ST170_M;
    _ColorRange = ColorRange_Compat_e::AVS_COLORRANGE_LIMITED;
    break;
  case Old_Avs_Matrix_e::AVS_OLD_MATRIX_PC_601:
    _Matrix = Matrix_e::AVS_MATRIX_ST170_M;
    _ColorRange = -1; // better no change the range ColorRange_Compat_e::AVS_COLORRANGE_FULL;
    break;
  case Old_Avs_Matrix_e::AVS_OLD_MATRIX_Rec709:
    _Matrix = Matrix_e::AVS_MATRIX_BT709;
    _ColorRange = ColorRange_Compat_e::AVS_COLORRANGE_LIMITED;
    break;
  case Old_Avs_Matrix_e::AVS_OLD_MATRIX_PC_709:
    _Matrix = Matrix_e::AVS_MATRIX_BT709;
    _ColorRange = -1; // better no change the range ColorRange_Compat_e::AVS_COLORRANGE_FULL;
    break;
  case Old_Avs_Matrix_e::AVS_OLD_MATRIX_Rec2020:
    _Matrix = Matrix_e::AVS_MATRIX_BT2020_NCL;
    _ColorRange = ColorRange_Compat_e::AVS_COLORRANGE_LIMITED;
    break;
  case Old_Avs_Matrix_e::AVS_OLD_MATRIX_PC_2020:
    _Matrix = Matrix_e::AVS_MATRIX_BT2020_NCL;
    _ColorRange = -1; // better no change the range ColorRange_Compat_e::AVS_COLORRANGE_FULL;
    break;
  case Old_Avs_Matrix_e::AVS_OLD_MATRIX_AVERAGE:
    _Matrix = Matrix_e::AVS_MATRIX_AVERAGE; // non-standard!
    _ColorRange = -1;
    break;
  }
  return true;
}


static bool is_paramstring_auto(const std::string &param) {
  return !lstrcmpi(param.c_str(), "auto"); // true is match
}

static bool is_paramstring_same(const std::string& param) {
  return !lstrcmpi(param.c_str(), "same"); // true is match
}

static bool is_paramstring_empty_or_auto(const std::string& param) {
  return param.empty() || !lstrcmpi(param.c_str(), "auto"); // true is match
}

static bool is_paramstring_empty_or_auto(const char* param) {
  if (!param)
    return true;
  return !lstrcmpi(param, "auto"); // true is match
}

// Two-part matrix string: "[name][:range]=>name:range", source => target. See convert.rst.
bool is_two_part_matrix(const char* matrix_name) {
  return matrix_name && strstr(matrix_name, "=>");
}

void matrix_check_no_conversion(const char* matrix_name, IScriptEnvironment* env) {
  if (is_two_part_matrix(matrix_name))
    env->ThrowError("Convert: matrix \"%s\": the \"from=>to\" form cannot be used here, there is no matrix conversion", matrix_name);
}

// One side of a two-part matrix string: name[:range]
static void split_matrix_side(std::string side, const char* matrix_name, std::string& name, std::string& range, IScriptEnvironment* env) {
  // spaces around "=>"
  const auto first = side.find_first_not_of(' ');
  side = first == std::string::npos ? "" : side.substr(first, side.find_last_not_of(' ') - first + 1);

  const auto colon = side.find(':');
  name = side.substr(0, colon);
  range = colon == std::string::npos ? "" : side.substr(colon + 1);
  if (range.find(':') != std::string::npos)
    env->ThrowError("Convert: matrix \"%s\": too many parts", matrix_name);
}

// Matrix of the YUV side in a two-part matrix string
static int get_two_part_yuv_matrix(const std::string& name, const char* matrix_name, IScriptEnvironment* env) {
  int matrix, range;
  if (getOldMatrix(name.c_str(), matrix, range)) {
    // Old-style names are rules for the range of both sides, they cannot describe one side. Average is not a standard matrix.
    if (matrix == Matrix_e::AVS_MATRIX_AVERAGE)
      env->ThrowError("Convert: matrix \"%s\": \"%s\" cannot be used with \"=>\", it is not a standard matrix", matrix_name, name.c_str());
    env->ThrowError("Convert: matrix \"%s\": \"%s\" cannot be used with \"=>\", use \"%s\" and a range", matrix_name, name.c_str(),
        matrix == Matrix_e::AVS_MATRIX_BT709 ? "709" : matrix == Matrix_e::AVS_MATRIX_BT2020_NCL ? "2020" : "170m");
  }
  getMatrix(name.c_str(), env, matrix); // throws when unknown, the name is not empty here
  return matrix;
}

// yuv -> rgb, rgb -> yuv, yuv -> yuv. auto_matrix and auto_range_in: from the frame properties of the source or the
// defaults; auto_matrix < 0: not known, it has to be given.
static void parse_two_part_matrix(bool rgb_in, bool rgb_out, const char* matrix_name, int auto_matrix, int auto_range_in, int default_range_out,
  int& _Matrix_In, int& _Matrix_Out, int& _ColorRange, int& _ColorRange_Out, IScriptEnvironment* env)
{
  const std::string s(matrix_name);
  const auto arrow = s.find("=>");
  if (s.find("=>", arrow + 2) != std::string::npos)
    env->ThrowError("Convert: matrix \"%s\": only one \"=>\" is allowed", matrix_name);

  std::string name_in, range_in, name_out, range_out;
  split_matrix_side(s.substr(0, arrow), matrix_name, name_in, range_in, env);
  split_matrix_side(s.substr(arrow + 2), matrix_name, name_out, range_out, env);

  const bool is_rgb_name_in = !lstrcmpi(name_in.c_str(), "rgb");
  const bool is_rgb_name_out = !lstrcmpi(name_out.c_str(), "rgb");

  // left side, the source: what is not given is auto
  if (is_paramstring_same(range_in))
    env->ThrowError("Convert: matrix \"%s\": \"same\" is only allowed on the right side of \"=>\"", matrix_name);
  if (!is_paramstring_empty_or_auto(name_in) && is_rgb_name_in != rgb_in)
    env->ThrowError("Convert: matrix \"%s\": the source is %s, \"%s\" on the left side of \"=>\" does not match", matrix_name,
      rgb_in ? "RGB" : "YUV", name_in.c_str());

  // right side, the target: always complete
  const bool has_name_out = !is_paramstring_empty_or_auto(name_out) && lstrcmpi(name_out.c_str(), "unspec");
  if (has_name_out && !rgb_out && !is_rgb_name_out)
    get_two_part_yuv_matrix(name_out, matrix_name, env); // Rec709, PC.709: their own error before the missing range
  if (!has_name_out || range_out.empty())
    env->ThrowError("Convert: matrix \"%s\": the right side of \"=>\" needs a matrix name and a range", matrix_name);
  if (is_rgb_name_out != rgb_out)
    env->ThrowError("Convert: matrix \"%s\": the target is %s, \"%s\" on the right side of \"=>\" does not match", matrix_name,
      rgb_out ? "RGB" : "YUV", name_out.c_str());

  if (rgb_in)
    _Matrix_In = Matrix_e::AVS_MATRIX_RGB;
  else {
    _Matrix_In = is_paramstring_empty_or_auto(name_in) ? Matrix_e::AVS_MATRIX_UNSPECIFIED : get_two_part_yuv_matrix(name_in, matrix_name, env);
    if (_Matrix_In == Matrix_e::AVS_MATRIX_UNSPECIFIED) {
      if (auto_matrix < 0)
        env->ThrowError("Convert: matrix \"%s\": the source has no _Matrix frame property, give its matrix on the left side of \"=>\"", matrix_name);
      _Matrix_In = auto_matrix;
    }
  }
  _Matrix_Out = rgb_out ? (int)Matrix_e::AVS_MATRIX_RGB : get_two_part_yuv_matrix(name_out, matrix_name, env);

  if (is_paramstring_empty_or_auto(range_in))
    _ColorRange = auto_range_in;
  else
    getColorRange(range_in.c_str(), env, _ColorRange); // throws when unknown

  if (is_paramstring_same(range_out))
    _ColorRange_Out = _ColorRange;
  else if (is_paramstring_auto(range_out))
    _ColorRange_Out = default_range_out;
  else
    getColorRange(range_out.c_str(), env, _ColorRange_Out);
}

// called from yuv <-> rgb and to_greyscale converters
void matrix_parse_merge_with_props_def(bool rgb_in, bool rgb_out, const char* matrix_name, const AVSMap* props, int& _Matrix, int& _ColorRange, int& _ColorRange_Out, int _Matrix_Default, int _ColorRange_Default, IScriptEnvironment* env) {
  // if once we'd like to use input colorrange when input is rgb (e.g. studio rgb of ColorBars is limited)
  int _ColorRange_In = rgb_in ? ColorRange_Compat_e::AVS_COLORRANGE_FULL : ColorRange_Compat_e::AVS_COLORRANGE_LIMITED;
  int _Default_ColorRange_Out = rgb_out ? ColorRange_Compat_e::AVS_COLORRANGE_FULL : ColorRange_Compat_e::AVS_COLORRANGE_LIMITED; // RGB -> YUV or YUV -> RGB

  if (props) {
    // _Range exists for RGB as well
    if (env->propNumElements(props, "_Range") > 0) {
      _ColorRange_In = range_value_flip((int)env->propGetIntSaturated(props, "_Range", 0, nullptr));
      _ColorRange_Default = _ColorRange_In;
      if (rgb_in && rgb_out) // rgb in and out: keep input
        _Default_ColorRange_Out = _ColorRange_In;
    }
    if (!rgb_in) {
      if (env->propNumElements(props, "_Matrix") > 0) {
        int tmp_matrix = (int)env->propGetIntSaturated(props, "_Matrix", 0, nullptr);
        if (tmp_matrix != Matrix_e::AVS_MATRIX_UNSPECIFIED)
          _Matrix_Default = tmp_matrix;
      }
    }
  }

  if (is_two_part_matrix(matrix_name)) {
    if (rgb_in == rgb_out) // Greyscale, Histogram
      matrix_check_no_conversion(matrix_name, env);
    int matrix_in, matrix_out;
    parse_two_part_matrix(rgb_in, rgb_out, matrix_name, _Matrix_Default, _ColorRange_In, _Default_ColorRange_Out,
      matrix_in, matrix_out, _ColorRange, _ColorRange_Out, env);
    _Matrix = rgb_in ? matrix_out : matrix_in;
    return;
  }

  // valid values:
  // old matrix name, optionally followed by 'auto' e.g. Rec709
  // matrix name, optionally followed by color range e.g. 709:limited 2020:f 601:full
  std::vector<std::string> splits;
  std::string split;

  if (matrix_name) {
    std::istringstream ss(matrix_name);
    while (std::getline(ss, split, ':'))
      splits.push_back(split);

    if (splits.size() > 2)
      env->ThrowError("Invalid matrix specifier, too many parts");
  }

  std::string s_matrix_name = splits.size() > 0 ? splits[0] : "";
  std::string s_color_range_name = splits.size() > 1 ? splits[1] : "";

  // PC.xxx is like xxx:same (same is not supported though)
  // recxxx is like xxx:l (limited)
  if (getOldMatrix(s_matrix_name.c_str(), _Matrix, _ColorRange)) {
    // old avs syntax: single matrix names
    if (_ColorRange < 0) {
      // PC.xx does not suggest neither limited, not full
      // keep input range
      _ColorRange = _ColorRange_In; // a default range is set for getting the matrix
      _ColorRange_Out = _ColorRange_In;
    } else {
      // _ColorRange was explicitely set by matrix
      if (rgb_in) {
        // RGB -> YUV
        _ColorRange_Out = _ColorRange;
        _ColorRange = _ColorRange_In; // a frame prop may override default RGB full input range
      }
      else {
        // YUV -> RGB
        // _ColorRange; // input range is defined by the matrix
        _ColorRange_Out = _Default_ColorRange_Out;
      }
    }
    if (!s_color_range_name.empty() && !is_paramstring_auto(s_color_range_name))
      env->ThrowError("Error: this 'old-style' matrix string can only be followed by 'auto' color range");
    return;
  }

  if (is_paramstring_empty_or_auto(s_matrix_name) || !getMatrix(s_matrix_name.c_str(), env, _Matrix)) {
    _Matrix = _Matrix_Default;
  }
  if (_Matrix == Matrix_e::AVS_MATRIX_UNSPECIFIED) {
    _Matrix = _Matrix_Default;
  }

  // new in 3.7.3: same range as input's, e.g. "709:same" is like "PC.709"
  if (is_paramstring_same(s_color_range_name)) {
    _ColorRange = _ColorRange_In;
    _ColorRange_Out = _ColorRange;
  }
  else if (is_paramstring_empty_or_auto(s_color_range_name) || !getColorRange(s_color_range_name.c_str(), env, _ColorRange)) {
    // not specified or auto
    // RGB -> YUV
    // YUV -> RGB
    _ColorRange = _ColorRange_In;
    _ColorRange_Out = _Default_ColorRange_Out;
  }
  else {
    if (rgb_in) {
      // RGB -> YUV
      _ColorRange_Out = _ColorRange;
      _ColorRange = _ColorRange_In; // a frame prop may override default RGB full input range
    }
    else {
      // YUV -> RGB
      // _ColorRange; // input range is defined by the matrix
      _ColorRange_Out = _Default_ColorRange_Out; // output rgb's range can be given only in the two-part form
    }
  }
}

void matrix_parse_merge_with_props(bool rgb_in, bool rgb_out, const char* matrix_name, const AVSMap* props, int& _Matrix, int& _ColorRange, int& ColorRange_Out, IScriptEnvironment * env) {
  int _Matrix_Default = Matrix_e::AVS_MATRIX_ST170_M; // Rec601 AVS_MATRIX_ST170_M (6-NTSC) and not AVS_MATRIX_BT470_BG (5-PAL)
  int _ColorRange_Default = ColorRange_Compat_e::AVS_COLORRANGE_LIMITED;
  matrix_parse_merge_with_props_def(rgb_in, rgb_out, matrix_name, props, _Matrix, _ColorRange, ColorRange_Out, _Matrix_Default, _ColorRange_Default, env);
}

void matrix_parse_yuv_to_yuv(const char* matrix_name, const AVSMap* props, bool is_grey, int& _Matrix_In, int& _Matrix_Out,
  int& _ColorRange_In, int& _ColorRange_Out, IScriptEnvironment* env)
{
  int auto_matrix = -1;
  if (env->propNumElements(props, "_Matrix") > 0) {
    auto_matrix = (int)env->propGetIntSaturated(props, "_Matrix", 0, nullptr);
    if (auto_matrix == Matrix_e::AVS_MATRIX_UNSPECIFIED)
      auto_matrix = -1;
  }
  if (auto_matrix < 0 && is_grey) // the matrix has no effect
    auto_matrix = Matrix_e::AVS_MATRIX_ST170_M;

  int auto_range = ColorRange_Compat_e::AVS_COLORRANGE_LIMITED;
  if (env->propNumElements(props, "_Range") > 0)
    auto_range = range_value_flip((int)env->propGetIntSaturated(props, "_Range", 0, nullptr));

  parse_two_part_matrix(false, false, matrix_name, auto_matrix, auto_range, ColorRange_Compat_e::AVS_COLORRANGE_LIMITED,
    _Matrix_In, _Matrix_Out, _ColorRange_In, _ColorRange_Out, env);

  double Kr, Kb;
  if (_Matrix_In == Matrix_e::AVS_MATRIX_AVERAGE || !GetKrKb(_Matrix_In, Kr, Kb) || !GetKrKb(_Matrix_Out, Kr, Kb))
    env->ThrowError("Convert: matrix \"%s\": matrix is not supported", matrix_name);
}

void chromaloc_parse_merge_with_props(VideoInfo& vi, const char* chromaloc_name, const AVSMap* props, int& _ChromaLocation, int _ChromaLocation_Default, IScriptEnvironment* env) {
  if (props) {
    if (vi.Is420() || vi.Is422() || vi.Is411() || vi.Is440() || vi.Is410()) {
      if (env->propNumElements(props, "_ChromaLocation") > 0) {
        _ChromaLocation_Default = (int)env->propGetIntSaturated(props, "_ChromaLocation", 0, nullptr);
      }
    }
    else {
      // Theoretically RGB and not subsampled formats must not have chroma location
      if (env->propNumElements(props, "_ChromaLocation") > 0) {
        // Uncommented for a while, just ignore when there is any
        // env->ThrowError("Error: _ChromaLocation property found at a non-subsampled source.");
      }
    }
  }

  if (is_paramstring_empty_or_auto(chromaloc_name) || !getChromaLocation(chromaloc_name, env, _ChromaLocation)) {
    _ChromaLocation = _ChromaLocation_Default;
  }
}

// See convert_helper.h
bool GetChromaSitingOffsets(int chromaloc, bool planeV, int xs, int ys, ChromaSitingOffsets& o) {
  enum { SITE_START, SITE_CENTER, SITE_END }; // H/V agnostic
  int h, v;
  // get per-axis siting for the chromaloc, then convert to offsets
  switch (chromaloc) {
  case ChromaLocation_e::AVS_CHROMA_LEFT:        h = SITE_START; v = SITE_CENTER; break;
  case ChromaLocation_e::AVS_CHROMA_CENTER:      h = SITE_CENTER; v = SITE_CENTER; break;
  case ChromaLocation_e::AVS_CHROMA_TOP_LEFT:    h = SITE_START; v = SITE_START; break;
  case ChromaLocation_e::AVS_CHROMA_TOP:         h = SITE_CENTER; v = SITE_START; break;
  case ChromaLocation_e::AVS_CHROMA_BOTTOM_LEFT: h = SITE_START; v = SITE_END; break;
  case ChromaLocation_e::AVS_CHROMA_BOTTOM:      h = SITE_CENTER; v = SITE_END; break;
  case ChromaLocation_e::AVS_CHROMA_DV:          h = SITE_START; v = planeV ? SITE_START : SITE_END; break;
  default: return false;
  }
  auto pos = [](int where, int s) {
    return where == SITE_START ? 0.0f : where == SITE_CENTER ? (s - 1) * 0.5f : (float)(s - 1);
  };
  // xs and ys are the subsampling divisor: 1 (no ss), 2 or 4.
  o.x = pos(h, xs);
  o.y = pos(v, ys);
  if (ys == 2 && chromaloc != ChromaLocation_e::AVS_CHROMA_DV) {
    // Interlaced vertical 2x subsampling: in a 4-row frame group, top-field chroma sits at frame
    // row y (between field rows 0 and 1), bottom-field chroma at frame row 2+y (between field
    // rows 0 and 1 of the bottom field, which starts at frame row 1).
    // E.g. mpeg2: 0.25 and 0.75.
    o.ty = o.y * 0.5f;
    o.by = o.y * 0.5f + 0.5f;
  }
  else {
    // ys == 1: no vertical subsampling, 0.
    // ys == 4 (4:1:0): a 4-row chroma group can't be split to a single offset per field;
    //       left flat (no known use case either)
    o.ty = o.by = o.y;
  }
  return true;
}

// See convert_helper.h
bool IsSameChromaSiting(int chromaloc1, int chromaloc2, int xs, int ys) {
  if (chromaloc1 == chromaloc2)
    return true;
  for (int planeV = 0; planeV <= 1; planeV++) {
    ChromaSitingOffsets o1, o2;
    if (!GetChromaSitingOffsets(chromaloc1, planeV != 0, xs, ys, o1) || !GetChromaSitingOffsets(chromaloc2, planeV != 0, xs, ys, o2))
      return false;
    if (o1.x != o2.x || o1.y != o2.y || o1.ty != o2.ty || o1.by != o2.by)
      return false;
  }
  return true;
}

// See convert_helper.h
const char* GetChromaLocationName(int chromaloc) {
  switch (chromaloc) {
  case ChromaLocation_e::AVS_CHROMA_LEFT:        return "left";
  case ChromaLocation_e::AVS_CHROMA_CENTER:      return "center";
  case ChromaLocation_e::AVS_CHROMA_TOP_LEFT:    return "top_left";
  case ChromaLocation_e::AVS_CHROMA_TOP:         return "top";
  case ChromaLocation_e::AVS_CHROMA_BOTTOM_LEFT: return "bottom_left";
  case ChromaLocation_e::AVS_CHROMA_BOTTOM:      return "bottom";
  case ChromaLocation_e::AVS_CHROMA_DV:          return "dv";
  default: return nullptr;
  }
}

// See convert_helper.h
bool IsSubsampledYUV(const VideoInfo& vi) {
  // note: planar only
  return vi.Is420() || vi.Is422() || vi.Is411() || vi.Is440() || vi.Is410();
}

// See convert_helper.h
bool GetChromaLocationFromProps(PClip clip, IScriptEnvironment* env, int& out_chromaloc) {
  const VideoInfo& vi = clip->GetVideoInfo();
  if (!IsSubsampledYUV(vi) && !vi.IsYUY2()) // YUY2: packed 4:2:2
    return false;
  auto frame0 = clip->GetFrame(0, env);
  const AVSMap* props = env->getFramePropsRO(frame0);
  if (env->propNumElements(props, "_ChromaLocation") <= 0)
    return false;
  const int chromaloc = (int)env->propGetIntSaturated(props, "_ChromaLocation", 0, nullptr);
  if (GetChromaLocationName(chromaloc) == nullptr)
    return false;
  out_chromaloc = chromaloc;
  return true;
}

// See convert_helper.h
int GetDefaultChromaLocation(const VideoInfo& vi) {
  // For some formats 'left' is not meaningful or not used
  return vi.Is440() ? ChromaLocation_e::AVS_CHROMA_TOP
    : vi.Is410() ? ChromaLocation_e::AVS_CHROMA_TOP_LEFT
    : ChromaLocation_e::AVS_CHROMA_LEFT;
}

// See convert_helper.h
int ResolveChromaLocation(PClip clip, const char* placement_name, IScriptEnvironment* env, bool* out_defined) {
  VideoInfo vi = clip->GetVideoInfo();
  if (out_defined)
    *out_defined = IsSubsampledYUV(vi) || vi.IsYUY2() || (!is_paramstring_empty_or_auto(placement_name) && *placement_name);
  // frame prop, if valid, else the format default; an explicit name overrides both
  int chromaloc_default;
  if (!GetChromaLocationFromProps(clip, env, chromaloc_default))
    chromaloc_default = GetDefaultChromaLocation(vi);
  int chromaloc = chromaloc_default;
  chromaloc_parse_merge_with_props(vi, placement_name, nullptr /* props: already merged */, chromaloc, chromaloc_default, env);
  return chromaloc;
}

void export_frame_props(VideoInfo& vi, AVSMap* props, int _Matrix, int _ColorRange, IScriptEnvironment* env) {
  // fixme: what to do with the special "AVERAGE" non standard matrix? Solution 1: delete entry
  if (_Matrix == Matrix_e::AVS_MATRIX_AVERAGE)
    env->propDeleteKey(props, "_Matrix");
  else if (_Matrix < 0)
    env->propDeleteKey(props, "_Matrix");
  else
    env->propSetInt(props, "_Matrix", _Matrix, AVSPropAppendMode::PROPAPPENDMODE_REPLACE);

  env->propSetInt(props, "_Range", range_value_flip(_ColorRange), AVSPropAppendMode::PROPAPPENDMODE_REPLACE);
}

/*  avsresize:
    The name of the frame properties that are read and set are: _ChromaLocation, _ColorRange, _Matrix, _Transfer, _Primaries
    The frame properties read and set the corresponding numerical index of the parameters. For example: matrix "709" has numerical index `1` and the frame property have value of `1`.
    If colorspace_op is not defined and there are frame properties, they are used for default source values.
    If colorspace_op is not defined and there are no frame properties or they are not supported, default values are used as before (there are default values for matrix, range and chromaloc).
    If colorspace_op is defined and you want to use the frame property for a source value, use "auto".
    If colorspace_op is defined and you use "auto" without frame property, the default value for that argument will be used if exist.
    If you use "auto" for argument with frame property that has value of 2 (unspec) and use anything different than "same" for destination, error will be raised.
    If you use "auto=>same" for matrix/transfer/primaries with frame property 2 (unspec) and you want to make colorspace conversion, error will be raised. For example:
*/

void update_Matrix_and_ColorRange(AVSMap* props, int theMatrix, int theColorRange, IScriptEnvironment* env)
{
  auto set_int_if_positive = [&](const char* key, int x)
  {
    if (x >= 0)
      env->propSetInt(props, key, x, AVSPropAppendMode::PROPAPPENDMODE_REPLACE);
    else
      env->propDeleteKey(props, key);
  };

  if (theColorRange == ColorRange_Compat_e::AVS_COLORRANGE_FULL || theColorRange == ColorRange_Compat_e::AVS_COLORRANGE_LIMITED)
    env->propSetInt(props, "_Range", range_value_flip(theColorRange), AVSPropAppendMode::PROPAPPENDMODE_REPLACE);
  else
    env->propDeleteKey(props, "_Range");

  set_int_if_positive("_Matrix", theMatrix);
  //set_int_if_positive("_Transfer", theTransferCharacteristics);
  //set_int_if_positive("_Primaries", theColorPrimaries);
}

void update_Transfer_and_Primaries(AVSMap* props, int theTransfer, int thePrimaries, IScriptEnvironment* env)
{
  auto set_int_if_positive = [&](const char* key, int x)
    {
      if (x >= 0)
        env->propSetInt(props, key, x, AVSPropAppendMode::PROPAPPENDMODE_REPLACE);
      else
        env->propDeleteKey(props, key);
    };
  set_int_if_positive("_Transfer", theTransfer);
  set_int_if_positive("_Primaries", thePrimaries);
}

void update_ChromaLocation(AVSMap* props, int theChromaLocation, IScriptEnvironment* env)
{
  auto set_int_if_positive = [&](const char* key, int x)
  {
    if (x >= 0)
      env->propSetInt(props, key, x, AVSPropAppendMode::PROPAPPENDMODE_REPLACE);
    else
      env->propDeleteKey(props, key);
  };

  set_int_if_positive("_ChromaLocation", theChromaLocation);
}

void update_ColorRange(AVSMap* props, int theColorRange, IScriptEnvironment* env)
{
  if (theColorRange == ColorRange_Compat_e::AVS_COLORRANGE_FULL || theColorRange == ColorRange_Compat_e::AVS_COLORRANGE_LIMITED)
    env->propSetInt(props, "_Range", range_value_flip(theColorRange), AVSPropAppendMode::PROPAPPENDMODE_REPLACE);
  else
    env->propDeleteKey(props, "_Range");
}

// For convert_float16_wrap: decides whether the 16 bit float wrapping is needed.
// is_float_bits: the bits argument is a float value (16.0 or 32.0, checked by GetBitsArg).
// half_out: the output is 16 bit float (bits=16.0, or no bits and a half source when target_can_be_half).
bool get_float16_conv_bits(const AVSValue& bits_arg, const char* name, bool src_half, bool target_can_be_half,
  IScriptEnvironment* env, bool& is_float_bits, bool& half_out)
{
  is_float_bits = false;
  half_out = false;
  bool bits_half = false;
  if (bits_arg.Defined()) {
    is_float_bits = !bits_arg.IsInt();
    GetBitsArg(bits_arg, name, &bits_half, env); // checks the value
    if (bits_half && !target_can_be_half)
      env->ThrowError("%s: 16 bit float output is not supported for this format", name);
    half_out = bits_half;
  }
  else
    half_out = src_half && target_can_be_half;
  return src_half || half_out || is_float_bits;
}
