AviSynth+ conversion paths
==========================

Which classes and pixel functions run for a format conversion, for those working on the
source code or looking for the reason of a speed or quality difference. It follows
``convert.cpp``, ``convert_planar.cpp``, ``convert_rgb.cpp``, ``convert_bits.cpp``,
``convert_float16.cpp`` and ``convert_yuv_to_rgb_fused.cpp`` of ``avs_core/convert``.
For the script syntax see :doc:`Convert <../corefilters/convert>`.

Pixel functions are listed from the fastest to the slowest, the first one the CPU supports is used.
A ``_mmx`` function exists in 32 bit x86 builds only, a ``_neon`` function on aarch64.
Where no NEON function is listed, aarch64 uses the C function, compiled for its CPU.

.. contents:: Table of contents
    :local:

Formats
-------

The paths depend on the format family and the subsampling. The bit depth selects only the pixel function,
except where a table says so.

.. table::
    :widths: auto

    +------------------+---------------------------------------------+-----------------------------------------------+
    | Family           | Subsampling                                 | Bit depth                                     |
    +==================+=============================================+===============================================+
    | Planar YUV, YUVA | 4:4:4, 4:2:2, 4:2:0, 4:1:1, 4:4:0, 4:1:0    | 8, 10, 12, 14, 16, 16 bit float, 32 bit float |
    +------------------+---------------------------------------------+-----------------------------------------------+
    | Y, YA            |                                             | 8, 10, 12, 14, 16, 16 bit float, 32 bit float |
    +------------------+---------------------------------------------+-----------------------------------------------+
    | Planar RGB, RGBA |                                             | 8, 10, 12, 14, 16, 16 bit float, 32 bit float |
    +------------------+---------------------------------------------+-----------------------------------------------+
    | Packed RGB       | RGB24, RGB32 (8 bit), RGB48, RGB64 (16 bit) | 8, 16                                         |
    +------------------+---------------------------------------------+-----------------------------------------------+
    | YUY2             | 4:2:2                                       | 8                                             |
    +------------------+---------------------------------------------+-----------------------------------------------+

4:1:1, 4:4:0 and 4:1:0 have no functions of their own: they run on the same paths as 4:2:0 and 4:2:2, only the
chroma resizer gets other sizes and offsets. The one exception is 4:4:0 to RGB24 and RGB32, see `YUV and YUY2 to RGB`_.

In the tables "any bit depth" means 8-16 bit integer and 32 bit float. 16 bit float is described separately, in
`16 bit float`_.

YUV and YUY2 to RGB
-------------------

Entry point: ``CreateConvertToRGB``. A YUY2 source first becomes YV16 (ConvertYUY2ToYV16_or_Y, see `YUY2 and YV16`_).

RGB24 and RGB32 have a fused filter, which makes the whole conversion in one step. Everything else, and RGB24 and
RGB32 when the fused filter is not available, goes through 4:4:4.

.. table::
    :widths: auto

    +---------------------------------------+---------------+----------------------------------------------------------------+
    | Source                                | Target        | Steps                                                          |
    +=======================================+===============+================================================================+
    | 8-16 bit 4:4:4, 4:2:2, 4:2:0,         | RGB24, RGB32  | ConvertYUVToPackedRGBFused.                                    |
    | 4:1:1, 4:1:0                          |               | Needs AVX2 or NEON, not with ``quality=true``.                 |
    +---------------------------------------+---------------+----------------------------------------------------------------+
    | 8 bit, no fused filter                | RGB24, RGB32  | 4:4:4, then ConvertYUV444ToRGB with packed output.             |
    |                                       |               | Not with ``quality=true``.                                     |
    +---------------------------------------+---------------+----------------------------------------------------------------+
    | Other bit depth, or ``quality=true``, | RGB24, RGB32  | 4:4:4, then ConvertYUV444ToRGB with 8 bit planar output, then  |
    | no fused filter                       |               | PlanarRGBtoPackedRGB                                           |
    +---------------------------------------+---------------+----------------------------------------------------------------+
    | Any bit depth                         | RGB48, RGB64  | 4:4:4, then ConvertYUV444ToRGB with 16 bit planar output, then |
    |                                       |               | PlanarRGBtoPackedRGB                                           |
    +---------------------------------------+---------------+----------------------------------------------------------------+
    | Any bit depth                         | Planar RGB(A) | 4:4:4, then ConvertYUV444ToRGB, with the bit depth change in   |
    |                                       |               | the same step                                                  |
    +---------------------------------------+---------------+----------------------------------------------------------------+

"No fused filter" is a 4:4:0, Y or 32 bit float source, or a CPU without AVX2 or NEON.
"4:4:4" is ConvertToPlanarGeneric with the chroma resizer, see `YUV to YUV`_; a 4:4:4 source skips it.

.. table::
    :widths: auto

    +-----------------------------------+------------------------------------+
    | Step                              | Pixel functions                    |
    +===================================+====================================+
    | ConvertYUV444ToRGB, packed output | convert_yv24_to_rgb_avx2           |
    |                                   | convert_yv24_to_rgb_ssse3 (RGB24)  |
    |                                   | convert_yv24_to_rgb_sse2           |
    |                                   | convert_yv24_to_rgb_mmx (no alpha) |
    |                                   | convert_yv24_to_rgb_neon           |
    |                                   | convert_yv24_to_rgb_c              |
    +-----------------------------------+------------------------------------+
    | ConvertYUV444ToRGB, planar output | convert_yuv_to_planarrgb_avx2      |
    |                                   | convert_yuv_to_planarrgb_sse2      |
    |                                   | convert_yuv_to_planarrgb_neon      |
    |                                   | convert_yuv_to_planarrgb_c         |
    +-----------------------------------+------------------------------------+
    | PlanarRGBtoPackedRGB              | See `Planar RGB`_                  |
    +-----------------------------------+------------------------------------+

The alpha plane is handled in ``ConvertYUV444ToRGB::GetFrame``: copied, converted to the new bit
depth by the function from ``get_convert_any_bits_functions``, or filled.

The fused filter
^^^^^^^^^^^^^^^^

``ConvertYUVToPackedRGBFused`` gives the same output as the steps it replaces: it uses the coefficients of the chroma
resizer and the arithmetic of the matrix function, but there is no 4:4:4 and no planar RGB frame in between. Any chroma
placement and chroma resizer works, 4:2:0 also with ``interlaced=true``, then the two fields are converted one after the
other.

It has two inner paths:

- Row path: the horizontally resized chroma rows are kept in a small ring, the vertical resize is done inside the matrix
  function. For RGB32 with at most 16 vertical taps; above 8 bits only when the RGB is full range (the default). NEON
  does not use it for 8 bit 4:4:4.
- Strip path, for the rest: chroma is resized to 4:4:4 for a few rows at a time, then the usual functions run on the strip.

.. table::
    :widths: auto

    +-------------------------------------+---------------------------------------------------------------------+
    | Step                                | Pixel functions                                                     |
    +=====================================+=====================================================================+
    | Horizontal chroma resize, 2x        | fused_resize_h_up2_avx512                                           |
    | (4:2:0, 4:2:2, up to 16 taps)       | fused_resize_h_up2_avx2                                             |
    |                                     | fused_resize_h_up2_neon                                             |
    +-------------------------------------+---------------------------------------------------------------------+
    | Horizontal chroma resize, other     | The function of the resizer, from ``FilteredResizeH::GetResampler`` |
    | (4:1:1, 4:1:0, long filters)        |                                                                     |
    +-------------------------------------+---------------------------------------------------------------------+
    | Row path, 8 bit, 3-16 vertical taps | convert_yuv_vpairs_to_rgb32_avx512                                  |
    |                                     | convert_yuv_vpairs_to_rgb32_avx2                                    |
    |                                     | convert_yuv_vtaps_to_rgb32_neon                                     |
    +-------------------------------------+---------------------------------------------------------------------+
    | Row path, 8 bit, other              | convert_yuv_vtaps_to_rgb32_avx512                                   |
    |                                     | convert_yuv_vtaps_to_rgb32_avx2                                     |
    |                                     | convert_yuv_vtaps_to_rgb32_neon                                     |
    +-------------------------------------+---------------------------------------------------------------------+
    | Row path, 10-16 bit                 | convert_yuv16_vtaps_to_rgb32_avx512                                 |
    |                                     | convert_yuv16_vtaps_to_rgb32_avx2                                   |
    |                                     | convert_yuv16_vtaps_to_rgb32_neon                                   |
    +-------------------------------------+---------------------------------------------------------------------+
    | Strip path, vertical chroma resize  | fused_resize_v_row_avx2                                             |
    |                                     | fused_resize_v_row_c                                                |
    +-------------------------------------+---------------------------------------------------------------------+
    | Strip path, 8 bit                   | convert_yuv444_to_rgb32_avx2 (RGB32)                                |
    |                                     | convert_yv24_to_rgb_avx2 (RGB24)                                    |
    |                                     | convert_yv24_to_rgb_neon                                            |
    +-------------------------------------+---------------------------------------------------------------------+
    | Strip path, 10-16 bit               | convert_yuv_to_planarrgb_avx2 or _c to 8 bit rows, then             |
    |                                     | convert_rgbp_to_rgba_avx2 (RGB32) or C code                         |
    +-------------------------------------+---------------------------------------------------------------------+

RGB to YUV and Y
----------------

Entry point: ``ConvertToPlanarGeneric::Create``. Packed RGB always goes through planar RGB, this is
faster on AVX2 than a direct conversion.

.. table::
    :widths: auto

    +---------------+-----------------------+---------------------------------------------+-----------------------------------------+
    | Source        | Target                | Steps                                       | Pixel functions                         |
    +===============+=======================+=============================================+=========================================+
    | Packed RGB    | any YUV, Y            | CreateConvertToRGB to planar RGB, RGBA when | See `Packed RGB to planar RGB`_         |
    |               |                       | the target keeps alpha, then as planar      |                                         |
    +---------------+-----------------------+---------------------------------------------+-----------------------------------------+
    | Planar RGB(A) | YUV 4:4:4, YUVA 4:4:4 | ConvertRGBToYUV444, with the bit depth      | convert_yuv_to_planarrgb_avx2           |
    |               |                       | change in the same step                     | convert_yuv_to_planarrgb_sse2           |
    |               |                       |                                             | convert_yuv_to_planarrgb_neon           |
    |               |                       |                                             | convert_yuv_to_planarrgb_c              |
    +---------------+-----------------------+---------------------------------------------+-----------------------------------------+
    | Planar RGB(A) | Y, YA                 | ConvertRGBToYUV444 with ``to_y=true``,      | The same functions, RGB_TO_Y direction, |
    |               |                       | only Y is written                           | no NEON function                        |
    +---------------+-----------------------+---------------------------------------------+-----------------------------------------+
    | Any RGB       | YUV 4:1:0, 4:1:1,     | As above to 4:4:4, then                     | Chroma resizer, see `YUV to YUV`_       |
    |               | 4:2:0, 4:2:2, 4:4:0   | ConvertToPlanarGeneric                      |                                         |
    +---------------+-----------------------+---------------------------------------------+-----------------------------------------+

The target bit depth is reached before the chroma is resized. Only a missing alpha plane is added
in a separate step (AddAlphaPlane for a 4:4:4 target, otherwise in ConvertToPlanarGeneric).

YUV to Y
--------

.. table::
    :widths: auto

    +---------------+------------------------+-------------------------------------------+-------------------------------+
    | Source        | Target                 | Steps                                     | Pixel functions               |
    +===============+========================+===========================================+===============================+
    | YUY2          | Y8                     | ConvertYUY2ToYV16_or_Y with ``to_y=true`` | convert_yuy2_to_y8_sse2       |
    |               |                        |                                           | convert_yuy2_to_y8_c          |
    +---------------+------------------------+-------------------------------------------+-------------------------------+
    | Planar YUV    | Y, same bit depth      | ConvertToPlanarGeneric                    | None, Subframe of the Y plane |
    +---------------+------------------------+-------------------------------------------+-------------------------------+
    | Planar YUVA   | YA, same bit depth     | ConvertToPlanarGeneric                    | BitBlt of Y and alpha         |
    +---------------+------------------------+-------------------------------------------+-------------------------------+
    | Planar YUV(A) | Y, YA, other bit depth | ConvertToPlanarGeneric, then ConvertBits  | As above, then `ConvertBits`_ |
    +---------------+------------------------+-------------------------------------------+-------------------------------+

YUV to YUV
----------

.. table::
    :widths: auto

    +------------+----------------------+------------------------------------------+----------------------------------------------+
    | Source     | Target               | Steps                                    | Pixel functions                              |
    +============+======================+==========================================+==============================================+
    | Planar YUV | Other subsampling    | ConvertToPlanarGeneric                   | Y: BitBlt. U, V: SwapUVToY and               |
    |            |                      |                                          | FilteredResize::CreateResize, per field      |
    |            |                      |                                          | when interlaced. Alpha: BitBlt or fill_plane |
    +------------+----------------------+------------------------------------------+----------------------------------------------+
    | Planar YUV | Same subsampling and | No conversion, the clip is returned,     | None                                         |
    |            | chroma placement,    | only alpha is added or removed           |                                              |
    |            | same bit depth       |                                          |                                              |
    +------------+----------------------+------------------------------------------+----------------------------------------------+
    | Planar YUV | Other bit depth      | ConvertToPlanarGeneric, then ConvertBits | See `ConvertBits`_                           |
    +------------+----------------------+------------------------------------------+----------------------------------------------+
    | Y, YA      | YUV                  | ConvertToPlanarGeneric                   | Y: BitBlt. U, V: fill_chroma with neutral    |
    +------------+----------------------+------------------------------------------+----------------------------------------------+

All subsampled formats, 4:1:1, 4:4:0 and 4:1:0 included, take the first row. A direction where the size does not change and
the placement gives no shift is not resized: 4:4:0 to 4:4:4 is a vertical resize only, 4:1:1 to 4:4:4 a horizontal one.
``interlaced=true`` counts only when the source or the target is 4:2:0.

Without a ``ChromaInPlacement`` parameter and a ``_ChromaLocation`` frame property the placement is "top" for 4:4:0,
"top_left" for 4:1:0, and "left" for the others.

Other matrix or range
^^^^^^^^^^^^^^^^^^^^^

A two-part matrix string, see :ref:`YUV → YUV <matrix_yuv_to_yuv>`. The steps are chosen in
``ConvertToPlanarGeneric::Create``.

.. table::
    :widths: auto

    +---------------------------------------+----------------------------------------------------------------------------------------------+
    | Case                                  | Steps                                                                                        |
    +=======================================+==============================================================================================+
    | Other matrix                          | 4:4:4 by ConvertToPlanarGeneric (a 4:4:4 source skips it), then ConvertYUV444Matrix with the |
    |                                       | range and bit depth change in the same step, then ConvertToPlanarGeneric to the target       |
    |                                       | subsampling                                                                                  |
    +---------------------------------------+----------------------------------------------------------------------------------------------+
    | Same matrix, other range or bit depth | ``_Matrix`` and ``_Range`` are set, then ConvertBits, then ConvertToPlanarGeneric if the     |
    |                                       | subsampling changes                                                                          |
    +---------------------------------------+----------------------------------------------------------------------------------------------+
    | Y, YA source                          | As the same matrix: there is no chroma to mix in                                             |
    +---------------------------------------+----------------------------------------------------------------------------------------------+

ConvertYUV444Matrix uses ``convert_yuv_to_planarrgb_avx2``, ``_sse2``, ``_neon`` or ``_c``, see `The matrix function`_.

YUY2 and YV16
-------------

.. table::
    :widths: auto

    +--------+--------+-----------------------------------------+---------------------------------------+
    | Source | Target | Steps                                   | Pixel functions                       |
    +========+========+=========================================+=======================================+
    | YUY2   | YV16   | ConvertYUY2ToYV16_or_Y                  | convert_yuy2_to_yv16_sse2             |
    |        |        |                                         | convert_yuy2_to_yv16_mmx              |
    |        |        |                                         | convert_yuy2_to_yv16_c                |
    +--------+--------+-----------------------------------------+---------------------------------------+
    | YV16   | YUY2   | ConvertYV16ToYUY2                       | convert_yv16_to_yuy2_sse2             |
    |        |        |                                         | convert_yv16_to_yuy2_mmx              |
    |        |        |                                         | convert_yv16_to_yuy2_c                |
    +--------+--------+-----------------------------------------+---------------------------------------+
    | Any    | YUY2   | Planar alpha removed, CreateYUV422 with | The path to 4:2:2, then the row above |
    |        |        | ``bits=8``, then ConvertYV16ToYUY2      |                                       |
    +--------+--------+-----------------------------------------+---------------------------------------+

A YUY2 source of any other conversion becomes YV16 first, then it runs on the 4:2:2 path.

Planar RGB
----------

.. table::
    :widths: auto

    +----------------------+----------------------+---------------------------------------+---------------------------+
    | Source               | Target               | Steps                                 | Pixel functions           |
    +======================+======================+=======================================+===========================+
    | Planar RGB           | Planar RGBA          | AddAlphaPlane                         | fill_plane                |
    +----------------------+----------------------+---------------------------------------+---------------------------+
    | Planar RGBA          | Planar RGB           | RemoveAlphaPlane                      | None, SubframePlanar      |
    +----------------------+----------------------+---------------------------------------+---------------------------+
    | Planar RGB(A), n bit | Planar RGB(A), m bit | Alpha add or remove, then ConvertBits | See `ConvertBits`_        |
    +----------------------+----------------------+---------------------------------------+---------------------------+
    | 8 or 16 bit          | RGB32, RGB64         | PlanarRGBtoPackedRGB                  | convert_rgbp_to_rgba_avx2 |
    |                      |                      |                                       | convert_rgbp_to_rgba_sse2 |
    |                      |                      |                                       | convert_rgbp_to_rgb_c     |
    +----------------------+----------------------+---------------------------------------+---------------------------+
    | 8 or 16 bit          | RGB24, RGB48         | PlanarRGBtoPackedRGB                  | convert_rgbp_to_rgb_c     |
    +----------------------+----------------------+---------------------------------------+---------------------------+
    | Other bit depth      | RGB24, RGB32,        | ConvertBits to 8 or 16 bit, then      | As above                  |
    |                      | RGB48, RGB64         | PlanarRGBtoPackedRGB                  |                           |
    +----------------------+----------------------+---------------------------------------+---------------------------+

Packed RGB to planar RGB
------------------------

.. table::
    :widths: auto

    +--------------+---------------+----------------------------------------+--------------------------------------------------+
    | Source       | Target        | Steps                                  | Pixel functions                                  |
    +==============+===============+========================================+==================================================+
    | RGB24, RGB48 | Planar RGB(A) | PackedRGBtoPlanarRGB, then ConvertBits | convert_rgb_to_rgbp_avx2 (width 32, 16 at RGB48) |
    |              |               | if the bit depth changes               | convert_rgb_to_rgbp_ssse3 (width 16, 8 at RGB48) |
    |              |               |                                        | convert_rgb_to_rgbp_sse2 (width 16, 8 at RGB48)  |
    |              |               |                                        | convert_rgb_to_rgbp_c                            |
    +--------------+---------------+----------------------------------------+--------------------------------------------------+
    | RGB32, RGB64 | Planar RGB(A) | PackedRGBtoPlanarRGB, then ConvertBits | convert_rgba_to_rgbp_avx512vbmi                  |
    |              |               | if the bit depth changes               | convert_rgba_to_rgbp_avx2                        |
    |              |               |                                        | convert_rgba_to_rgbp_ssse3                       |
    |              |               |                                        | convert_rgba_to_rgbp_sse2                        |
    |              |               |                                        | convert_rgb_to_rgbp_c                            |
    +--------------+---------------+----------------------------------------+--------------------------------------------------+

Packed RGB to packed RGB
------------------------

A bit depth change between 8 and 16 bit comes first, by ConvertBits.

.. table::
    :widths: auto

    +--------+--------+-----------+------------------------------+
    | Source | Target | Steps     | Pixel functions              |
    +========+========+===========+==============================+
    | RGB24  | RGB32  | RGBtoRGBA | convert_rgb24_to_rgb32_ssse3 |
    |        |        |           | convert_rgb24_to_rgb32_neon  |
    |        |        |           | convert_rgb24_to_rgb32_c     |
    +--------+--------+-----------+------------------------------+
    | RGB48  | RGB64  | RGBtoRGBA | convert_rgb48_to_rgb64_ssse3 |
    |        |        |           | convert_rgb48_to_rgb64_neon  |
    |        |        |           | convert_rgb48_to_rgb64_c     |
    +--------+--------+-----------+------------------------------+
    | RGB32  | RGB24  | RGBAtoRGB | convert_rgb32_to_rgb24_ssse3 |
    |        |        |           | convert_rgb32_to_rgb24_sse2  |
    |        |        |           | convert_rgb32_to_rgb24_neon  |
    |        |        |           | convert_rgb32_to_rgb24_c     |
    +--------+--------+-----------+------------------------------+
    | RGB64  | RGB48  | RGBAtoRGB | convert_rgb64_to_rgb48_ssse3 |
    |        |        |           | convert_rgb64_to_rgb48_neon  |
    |        |        |           | convert_rgb64_to_rgb48_c     |
    +--------+--------+-----------+------------------------------+

ConvertBits
-----------

The pixel functions come from ``get_convert_any_bits_functions`` (``convert_bits.cpp``), for luma, chroma
and alpha separately. Each has variants for limited and full range, and for dither. Without ``fulls`` the source range
is read from the ``_Range`` property of each frame.

.. table::
    :widths: auto

    +--------------------------------------------+-----------------------------------+
    | From, to                                   | Pixel functions                   |
    +============================================+===================================+
    | 8-16 bit to 8-16 bit                       | convert_uint_avx2                 |
    |                                            | convert_uint_sse41                |
    |                                            | convert_uint_limited_avx2         |
    |                                            | convert_uint_limited_sse41        |
    |                                            | convert_uint_c                    |
    |                                            | convert_uint_limited_c            |
    +--------------------------------------------+-----------------------------------+
    | 8-16 bit to 8-16 bit, ordered dither       | convert_ordered_dither_uint_avx2  |
    |                                            | convert_ordered_dither_uint_sse41 |
    |                                            | convert_ordered_dither_uint_neon  |
    |                                            | convert_ordered_dither_uint_c     |
    +--------------------------------------------+-----------------------------------+
    | 8-16 bit to 8-16 bit, Floyd-Steinberg      | convert_uint_floyd_c              |
    +--------------------------------------------+-----------------------------------+
    | 8-16 bit to 32 bit float                   | convert_uintN_to_float_avx2       |
    |                                            | convert_uintN_to_float_c          |
    +--------------------------------------------+-----------------------------------+
    | 32 bit float to 8-16 bit                   | convert_32_to_uintN_avx2          |
    |                                            | convert_32_to_uintN_sse41         |
    |                                            | convert_32_to_uintN_c             |
    +--------------------------------------------+-----------------------------------+
    | 32 bit float to 32 bit float, range change | convert_float_to_float_avx512     |
    |                                            | convert_float_to_float_avx2       |
    |                                            | convert_float_to_float_c          |
    +--------------------------------------------+-----------------------------------+
    | To or from 16 bit float                    | See `16 bit float`_               |
    +--------------------------------------------+-----------------------------------+

Dither may add steps before the last one:

- A 32 or 16 bit float source is converted to integer first, without dither: to 16 bit, for ordered dither to at most
  8 bits above ``dither_bits``.
- Ordered dither of an integer source more than 8 bits above ``dither_bits`` gets the same first step.
- Packed RGB is dithered as planar RGB, and packed again.

16 bit float
------------

The colour converters have no 16 bit float code of their own. ``convert_float16_wrap`` (``convert_helper.h``) puts them
between two ConvertBits steps, and they run on 32 bit float:

.. table::
    :widths: auto

    +------------------------------------------+-------------------------------------------------------------------------------------+
    | Case                                     | Steps                                                                               |
    +==========================================+=====================================================================================+
    | 16 bit float source                      | ConvertBits to 32 bit float, then the 32 bit float path. Without ``bits`` a planar  |
    |                                          | target is converted back to 16 bit float.                                           |
    +------------------------------------------+-------------------------------------------------------------------------------------+
    | ``bits=16.0``, any source                | The path of the source to a 32 bit float target, then ConvertBits to 16 bit float   |
    +------------------------------------------+-------------------------------------------------------------------------------------+
    | 16 bit float source, RGB24-RGB64 or YUY2 | ConvertBits to 32 bit float, then the 32 bit float path to 8 or 16 bit. There is no |
    |                                          | 16 bit float target here. ConvertToRGB needs ``bits``.                              |
    +------------------------------------------+-------------------------------------------------------------------------------------+

The first step is exact, so the result is that of the 32 bit float conversion, rounded once. The two steps
are there even when the conversion itself has nothing to do, e.g. ConvertToYUV420 on a 16 bit float 4:2:0 clip.

ConvertBits works with rows: a 16 bit float row is widened to 32 bit float, converted by the 32 bit float function of
`ConvertBits`_, and narrowed when the target is 16 bit float.

.. table::
    :widths: auto

    +-------------------------------------------+--------------------------------------------------+
    | Step                                      | Pixel functions                                  |
    +===========================================+==================================================+
    | Row, 16 bit float to 32 bit float         | convert_half_to_float_row_avx512                 |
    |                                           | convert_half_to_float_row_avx2 (with F16C)       |
    |                                           | convert_half_to_float_row_neon                   |
    |                                           | convert_half_to_float_row_c                      |
    +-------------------------------------------+--------------------------------------------------+
    | Row, 32 bit float to 16 bit float         | convert_float_to_half_row_avx512                 |
    |                                           | convert_float_to_half_row_avx2 (with F16C)       |
    |                                           | convert_float_to_half_row_neon                   |
    |                                           | convert_float_to_half_row_c                      |
    +-------------------------------------------+--------------------------------------------------+
    | Range change between 16 and 32 bit float, | convert_range_h2h_avx512, _h2f_, _f2h_           |
    | or 16 and 16, in one step                 | convert_range_h2h_avx2, _h2f_, _f2h_ (with F16C) |
    |                                           | Otherwise by rows, as above                      |
    +-------------------------------------------+--------------------------------------------------+

The matrix function
-------------------

``convert_yuv_to_planarrgb_avx2``, ``_sse2``, ``_neon`` and ``_c`` (``convert_planar.cpp``) are templates, each for all the
matrix conversions. The direction is a template parameter, alpha is not handled here but in the calling ``GetFrame``.

.. table::
    :widths: auto

    +---------------------+----------------------------------------+---------------+---------------+
    | ConversionDirection | Used by                                | Source planes | Target planes |
    +=====================+========================================+===============+===============+
    | YUV_TO_RGB          | ConvertYUV444ToRGB, planar output;     | Y, U, V       | G, B, R       |
    |                     | ConvertYUVToPackedRGBFused, strip path |               |               |
    +---------------------+----------------------------------------+---------------+---------------+
    | RGB_TO_YUV          | ConvertRGBToYUV444                     | G, B, R       | Y, U, V       |
    +---------------------+----------------------------------------+---------------+---------------+
    | RGB_TO_Y            | ConvertRGBToYUV444 with ``to_y=true``  | G, B, R       | Y             |
    +---------------------+----------------------------------------+---------------+---------------+
    | YUV_TO_YUV          | ConvertYUV444Matrix, other matrix      | Y, U, V       | Y, U, V       |
    +---------------------+----------------------------------------+---------------+---------------+

There is no NEON function for ``RGB_TO_Y``. RGB → RGB has no matrix: range and bit depth changes are done by ConvertBits.

Inside it, ``YuvRgbConversionType`` selects the arithmetic:

.. table::
    :widths: auto

    +----------------------+---------------------------------------------------------------------+
    | YuvRgbConversionType | Used for                                                            |
    +======================+=====================================================================+
    | NATIVE_INT           | Same bit depth, integer matrix                                      |
    +----------------------+---------------------------------------------------------------------+
    | FORCE_FLOAT          | Float matrix: float input, float output, and ``quality=true``       |
    +----------------------+---------------------------------------------------------------------+
    | BITCONV_INT_LIMITED  | Bit depth change, limited range target, integer matrix and shifting |
    +----------------------+---------------------------------------------------------------------+
    | BITCONV_INT_FULL     | Bit depth change, full range target, float matrix                   |
    +----------------------+---------------------------------------------------------------------+

RGB to YUV and Y from 16 bit to an integer target always uses the float matrix: the integer one would need 64 bits.
The NEON function has no such template parameter, but it chooses in the same way.
