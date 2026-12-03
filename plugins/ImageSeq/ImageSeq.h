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

#ifndef __Image_Sequence_H__
#define __Image_Sequence_H__

#include "il.h"
#include <avs/config.h>
#ifdef AVS_WINDOWS
#include <avs/win.h>
#else
#include <avs/posix.h>
#endif

#include <cassert>
#include <fstream>
#include <string>
#include <atomic>
#include <mutex>

#ifndef AVS_WINDOWS
typedef uint16_t      WORD;
typedef int32_t       LONG;
typedef uint32_t      DWORD;

typedef struct tagBITMAPFILEHEADER {
  WORD    bfType;
  DWORD   bfSize;
  WORD    bfReserved1;
  WORD    bfReserved2;
  DWORD   bfOffBits;
} BITMAPFILEHEADER;

typedef struct tagBITMAPINFOHEADER {
  DWORD      biSize;
  LONG       biWidth;
  LONG       biHeight;
  WORD       biPlanes;
  WORD       biBitCount;
  DWORD      biCompression;
  DWORD      biSizeImage;
  LONG       biXPelsPerMeter;
  LONG       biYPelsPerMeter;
  DWORD      biClrUsed;
  DWORD      biClrImportant;
} BITMAPINFOHEADER;

#endif

// Path buffers: a UTF-8 name takes up to 3 bytes for one UTF-16 unit of a Windows path
#ifdef AVS_WINDOWS
#define IMAGESEQ_PATH_BUF (MAX_PATH * 3 + 1)
#else
#define IMAGESEQ_PATH_BUF (PATH_MAX + 1)
#endif

// File names: utf8=false is the system code page (ANSI) on Windows, utf8=true is UTF-8. Elsewhere names are bytes.
// Absolute path of name (empty: the current directory) into buf; false if it does not fit or fails.
bool ImageSeqFullPath(const char* name, bool utf8, char* buf, size_t bufsize);
// Open a stream for name.
void ImageSeqOpen(std::ifstream& file, const char* name, bool utf8);
void ImageSeqOpen(std::ofstream& file, const char* name, bool utf8);
// DevIL load/save by name. DevIL takes ANSI names: a UTF-8 name that the code page cannot hold goes through a
// file handle. open_err: IL_COULD_NOT_OPEN_FILE etc. when the file could not be opened here (not in DevIL's
// error stack), else IL_NO_ERROR.
ILboolean ImageSeqLoad(const char* name, bool utf8, ILenum& open_err);
ILboolean ImageSeqSave(const char* name, bool utf8, ILenum& open_err);
void ImageSeqDelete(const char* name, bool utf8);
// File name for messages: UTF-8 (as in Import, AviSource); an ANSI name (utf8=false, Windows) is converted
std::string ImageSeqMsgName(const char* name, bool utf8);
// Message on the frame; text is UTF-8: ApplyMessageEx(utf8=true) on an interface V12 core, else converted to ANSI
void ImageSeqMessage(IScriptEnvironment* env, PVideoFrame* frame, const VideoInfo& vi, const char* text);

class ImageWriter : public GenericVideoFilter
/**
  * Class to write video as a sequence of images
 **/
{
public:
  ImageWriter(PClip _child, const char * _base_name, const int _start, const int _end, const char * _ext, bool _info, bool _utf8, IScriptEnvironment* env);
  ~ImageWriter();
  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env);

private:
  void fileWrite(std::ostream & file, const BYTE * srcPtr, const int pitch, const int row_size, const int height);

  bool info;
  bool utf8; // file name in UTF-8 (Windows)

  char base_name[IMAGESEQ_PATH_BUF];
  const char * ext;
  int start;
  int end;

  bool should_flip;

  BITMAPFILEHEADER fileHeader;
  BITMAPINFOHEADER infoHeader;
};


class ImageReader : public IClip
/**
  * Class to read image sequences into video buffers
 **/
{
public:
  ImageReader(const char * _base_name, const int _start, const int _end,
              const double _fps, bool _use_DevIL, bool _info, const char * _pixel,
              bool _animation, bool _utf8, IScriptEnvironment* env);
  ~ImageReader();

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env);

  void __stdcall GetAudio(void* buf, int64_t start, int64_t count, IScriptEnvironment* env) {}
  const VideoInfo& __stdcall GetVideoInfo() { return vi; }
  bool __stdcall GetParity(int n) { return false; }
  int __stdcall SetCacheHints(int cachehints,int frame_range) { return 0; };

  int  framecopies;

private:
  void fileRead(std::istream & file, BYTE * dstPtr, const int pitch, const int row_size, const int height);
  void BlankFrame(PVideoFrame & frame);
  void BlankApplyMessage(PVideoFrame & frame, const char * text, IScriptEnvironment * env);
  bool checkProperties(std::ifstream & file, PVideoFrame & frame, IScriptEnvironment * env);

  char base_name[IMAGESEQ_PATH_BUF];
  const int start;
  bool use_DevIL;
  bool info;
  bool animation;
  bool utf8; // file name in UTF-8 (Windows)

  VideoInfo vi;

  char filename[IMAGESEQ_PATH_BUF];
  bool should_flip;

  BITMAPFILEHEADER fileHeader;
  BITMAPINFOHEADER infoHeader;
};


const char *const getErrStr(ILenum err);

// Since devIL isn't threadsafe, we need to ensure that only one thread at the time requests frames
extern std::mutex DevIL_mutex;
extern volatile ILint DevIL_Version;

#endif // __Image_Sequence_H__
