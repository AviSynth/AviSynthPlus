/*
  ConditionalReader  (c) 2004 by Klaus Post

  This program is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program; if not, write to the Free Software
  Foundation, Inc., 675 Mass Ave, Cambridge, MA 02139, USA.

  The author can be contacted at:
  sh0dan[at]stofanet.dk
*/

#include "conditional_reader.h"
#include "../core/internal.h"
#include "../core/strings.h"
#include "../core/parser/scriptparser.h"
#include <cstdlib>

#ifdef AVS_WINDOWS
    #include <avs/win.h>
#else
    #include <avs/posix.h>
#endif

#include <avs/minmax.h>
#include "../core/parser/scriptparser.h"
#include "../core/AVSMap.h"
#include <avs/filesystem.h>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <string>
#include <cstring>
#include "../convert/convert_helper.h"
#include <regex>


/*****************************************************************************
 *  Helper code from XviD (http://www.xvid.org)
 *
 *  Copyright (C)      2002 Foxer <email?>
 *                     2002 Dirk Knop <dknop@gwdg.de>
 *                2002-2003 Edouard Gomez <ed.gomez@free.fr>
 *                     2003 Pete Ross <pross@xvid.org>
 *****************************************************************************/

/* Default buffer size for reading lines */
#define BUF_SZ   1024


/* This function returns an allocated string containing a complete line read
 * from the file starting at the current position */
static char *
readline(FILE *f)
{
  char *buffer = NULL;
  int buffer_size = 0;
  int pos = 0;

  for (;;) {
    int c;

    /* Read a character from the stream */
    c = fgetc(f);

    /* Is that EOF or new line ? */
    if(c == EOF || c == '\n')
      break;

    /* Do we have to update buffer ? */
    if(pos >= buffer_size - 1) {
      buffer_size += BUF_SZ;
      char *tmpbuffer = (char*)realloc(buffer, buffer_size);
      if (tmpbuffer == NULL) {
        free(buffer);
        return(NULL);
        }
      buffer = tmpbuffer;
    }

    buffer[pos] = (char)c;
    pos++;
  }

  /* Read \n or EOF */
  if (buffer == NULL) {
    /* EOF, so we reached the end of the file, return NULL */
    if(feof(f))
      return(NULL);

    /* Just an empty line with just a newline, allocate a 1 byte buffer to
     * store a zero length string */
    buffer = (char*)malloc(1);
    if(buffer == NULL)
      return(NULL);
  }

  /* Zero terminated string */
  if (pos && buffer[pos-1] == '\r')
    buffer[pos-1] = '\0';
  else
    buffer[pos] = '\0';

  return(buffer);
}

/* This function returns a pointer to the first non space char in the given
 * string or the end of the string */

static char *
skipspaces(char *string)
{
  if (string == NULL) return(NULL);

  while (*string != '\0') {
    /* Test against space chars */
    if (!isAsciiSpace(*string)) return(string);
    string++;
  }
  return(string);
}

/* This function returns a pointer to the first space char in the given
 * string or the end of the string */

static char *
findspace(char *string)
{
  if (string == NULL) return(NULL);

  while (*string != '\0') {
    /* Test against space chars */
    if (isAsciiSpace(*string)) return(string);
    string++;
  }
  return(string);
}

/* This function returns a boolean that tells if the string is only a
 * comment */
static int
iscomment(char *string)
{
  const char comments[] =
    {
      '#',';', '%', '\0'
    };
  const char *cmtchar = comments;
  int iscomment = 0;

  if (string == NULL) return(1);

  string = skipspaces(string);

  while(*cmtchar != '\0') {
    if(*string == *cmtchar) {
      iscomment = 1;
      break;
    }
    cmtchar++;
  }

  return(iscomment);
}


// Opens a file whose name is UTF-8 (utf8=true) or ANSI. Windows only differs: elsewhere names are bytes.
static FILE* OpenNamedFile(const char* name, const char* mode, bool utf8)
{
#ifdef AVS_WINDOWS
  if (utf8) {
    auto wname = Utf8ToWideChar(name);
    auto wmode = Utf8ToWideChar(mode);
    return _wfopen(wname.get(), wmode.get());
  }
#else
  (void)utf8;
#endif
  return fopen(name, mode);
}

// File names in error messages are UTF-8 (as in Import, AviSource): an ANSI name (utf8=false, Windows) is converted
static std::string MsgName(const char* name, bool utf8)
{
#ifdef AVS_WINDOWS
  if (!utf8)
    return AnsiToUtf8(name).get();
#else
  (void)utf8;
#endif
  return name;
}

// Reader ------------------------------------------------


ConditionalReader::ConditionalReader(PClip _child, const char* filename, const char _varname[],
  bool _show, const char *_condVarSuffix, bool _local, bool utf8, IScriptEnvironment* env)
 : GenericVideoFilter(_child), show(_show), mode(MODE_UNKNOWN), offset(0), local(_local), stringcache(0)
{
  FILE * f;
  char *line = 0;
  int lines;

  variableName = _varname; // std::string
  if (_condVarSuffix[0])
    variableName += _condVarSuffix; // append if parameter exists
  variableNameFixed = env->SaveString(variableName.c_str());

  if ((f = OpenNamedFile(filename, "rb", utf8)) == NULL)
    env->ThrowError("ConditionalReader: Could not open file '%s'.", MsgName(filename, utf8).c_str());

  // A UTF-8 BOM (an editor may save one) is skipped, it would hide the first keyword
  {
    unsigned char bom[3];
    if (fread(bom, 1, 3, f) != 3 || bom[0] != 0xEF || bom[1] != 0xBB || bom[2] != 0xBF)
      fseek(f, 0, SEEK_SET);
  }

  lines = 0;

  try {
    while ((line = readline(f)) != NULL) {
      char *ptr;
      int fields;

      lines++;

      /* We skip spaces */
      ptr = skipspaces(line);

      /* Skip coment lines or empty lines */
      if(iscomment(ptr) || *ptr == '\0') {
        free(line);
        line = 0;
        continue;
      }

      if (mode == MODE_UNKNOWN) {
        // We have not recieved a mode - We expect type.
        char* keyword = ptr;

        ptr = findspace(ptr);
        if (*ptr) {
          *ptr++ = '\0';
          if (!lstrcmpi(keyword, "type")) {
            /* We skip spaces */
            char* type = skipspaces(ptr);

            ptr = findspace(type);
            *ptr = '\0';

            if (!lstrcmpi(type, "int")) {
              mode = MODE_INT;
              intVal = new int[vi.num_frames];
            } else if (!lstrcmpi(type, "float")) {
              mode = MODE_FLOAT;
              floatVal = new double[vi.num_frames];
            } else if (!lstrcmpi(type, "bool")) {
              mode = MODE_BOOL;
              boolVal = new bool[vi.num_frames];
            } else if (!lstrcmpi(type, "string")) {
              mode = MODE_STRING;
              stringVal = new const char*[vi.num_frames];
            } else {
              ThrowLine("ConditionalReader: Unknown 'Type' specified in line %d", lines, env);
            }// end if compare type
            SetRange(0, vi.num_frames-1, AVSValue());
          }// end if compare keyword
        }// end if fields

      } else { // We have a defined mode and allocated the values.

        char* keyword = ptr;
        char* type = findspace(keyword);

        if (*type) *type++ = '\0';

        if (!lstrcmpi(keyword, "default")) {
          AVSValue def = ConvertType(type, lines, env);
          SetRange(0, vi.num_frames-1, def);

        } else if (!lstrcmpi(keyword, "offset")) {
          fields = sscanf(type, "%d", &offset);
          if (fields != 1)
            ThrowLine("ConditionalReader: Could not read Offset in line %d", lines, env);

        } else if (keyword[0] == 'R' || keyword[0] == 'r') {  // Range
          int start;
          int stop;

          type = skipspaces(type);
          fields = sscanf(type, "%d", &start);

          type = findspace(type);
          type = skipspaces(type);
          fields += sscanf(type, "%d", &stop);

          type = findspace(type);
          if (!*type || fields != 2)
            ThrowLine("ConditionalReader: Could not read Range in line %d", lines, env);

          if (start > stop)
            ThrowLine("ConditionalReader: The Range start frame is after the end frame in line %d", lines, env);

          AVSValue set = ConvertType(type+1, lines, env);
          SetRange(start, stop, set);

        } else if (keyword[0] == 'I' || keyword[0] == 'i') {  // Interpolate
          if (mode == MODE_BOOL)
            ThrowLine("ConditionalReader: Cannot Interpolate booleans in line %d", lines, env);

          if (mode == MODE_STRING)
            ThrowLine("ConditionalReader: Cannot Interpolate strings in line %d", lines, env);

          type = skipspaces(type);
          int start;
          int stop;
          char start_value[64];
          char stop_value[64];
          fields = sscanf(type, "%d %d %63s %63s", &start, &stop, start_value, stop_value);

          if (fields != 4)
            ThrowLine("ConditionalReader: Could not read Interpolation range in line %d", lines, env);
          if (start > stop)
            ThrowLine("ConditionalReader: The Interpolation start frame is after the end frame in line %d", lines, env);

          start_value[63] = '\0';
          AVSValue set_start = ConvertType(start_value, lines, env);

          stop_value[63] = '\0';
          AVSValue set_stop = ConvertType(stop_value, lines, env);

          const int range = stop-start;
          const double diff = (set_stop.AsFloat() - set_start.AsFloat()) / range;
          for (int i = 0; i<=range; i++) {
            const double n = i * diff + set_start.AsFloat();
            SetFrame(i+start, (mode == MODE_FLOAT)
                    ? AVSValue(n)
                    : AVSValue((int)(n+0.5)));
          }
        } else {
          int cframe;
          fields = sscanf(keyword, "%d", &cframe);
          if ((*type || mode == MODE_STRING) && fields == 1) { // allow empty string
            AVSValue set = ConvertType(type, lines, env);
            SetFrame(cframe, set);
          } else {
            ThrowLine("ConditionalReader: Do not understand line %d", lines, env);
          }
        }

      } // End we have defined type
      free(line);
      line = 0;
    }// end while still some file left to read.
  }
  catch (...) {
    free(line);
    fclose(f);
    CleanUp();
    throw;
  }

  /* We are done with the file */
  fclose(f);

  if (mode == MODE_UNKNOWN)
    env->ThrowError("ConditionalReader: Type was not defined!");

}



// Converts from the char array given to the type specified.

AVSValue ConditionalReader::ConvertType(const char* content, int line, IScriptEnvironment* env)
{
  if (mode == MODE_UNKNOWN)
    ThrowLine("ConditionalReader: Type has not been defined. Line %d", line, env);

  int fields;
  switch (mode) {
    case MODE_INT:
      int ival;
      fields = sscanf(content, "%d", &ival);
      if (fields != 1)
        ThrowLine("ConditionalReader: Could not find an expected integer at line %d!", line, env);

      return AVSValue(ival);

    case MODE_FLOAT: {
      const char* end;
      const double fval = strtod_c(content, &end); // '.' regardless of the locale, unlike sscanf
      if (end == content)
        ThrowLine("ConditionalReader: Could not find an expected float at line %d!", line, env);

      return AVSValue(fval);
    }

    case MODE_BOOL:
      char bval[8];
      bval[0] = '\0';
      fields = sscanf(content, "%7s", bval);
      bval[7] = '\0';
      if (!lstrcmpi(bval, "true")) {
        return AVSValue(true);
      }
      else if (!lstrcmpi(bval, "t")) {
        return AVSValue(true);
      }
      else if (!lstrcmpi(bval, "yes")) {
        return AVSValue(true);
      }
      else if (!lstrcmp(bval, "1")) {
        return AVSValue(true);
      }
      else if (!lstrcmpi(bval, "false")) {
        return AVSValue(false);
      }
      else if (!lstrcmpi(bval, "f")) {
        return AVSValue(false);
      }
      else if (!lstrcmpi(bval, "no")) {
        return AVSValue(false);
      }
      else if (!lstrcmp(bval, "0")) {
        return AVSValue(false);
      }
      ThrowLine("ConditionalReader: Boolean value was not true or false in line %d", line, env);

    case MODE_STRING:
      StringCache *str;

      // Look for an existing duplicate
      for (str = stringcache; str; str = str->next ) {
        if (!lstrcmp(str->string, content)) break;
      }
      // Could not find one, add it
      if (!str) {
        str = new StringCache;
        str->string = _strdup(content);
        str->next   = stringcache;
        stringcache = str;
      }
      return AVSValue(str->string);
  }
  return AVSValue();
}


// Sets range with both start and stopframe inclusive.

void ConditionalReader::SetRange(int start_frame, int stop_frame, AVSValue v) {
  int i;
  start_frame = max(start_frame+offset, 0);
  stop_frame = min(stop_frame+offset, vi.num_frames-1);
  int p;
  double q;
  bool r;
  const char* s;

  switch (mode) {
    case MODE_INT:
      p = v.Defined() ? v.AsInt() : 0;
      for (i = start_frame; i <= stop_frame; i++) {
        intVal[i] = p;
      }
      break;
    case MODE_FLOAT:
      q = v.Defined() ? v.AsFloat() : 0.0;
      for (i = start_frame; i <= stop_frame; i++) {
        floatVal[i] = q;
      }
      break;
    case MODE_BOOL:
      r = v.Defined() ? v.AsBool() : false;
      for (i = start_frame; i <= stop_frame; i++) {
        boolVal[i] = r;
      }
      break;
    case MODE_STRING:
      s = v.AsString("");
      for (i = start_frame; i <= stop_frame; i++) {
        stringVal[i] = s;
      }
      break;
  }
}

// Sets the value of one frame.

void ConditionalReader::SetFrame(int framenumber, AVSValue v) {

  if ((framenumber+offset) < 0 || (framenumber+offset) > vi.num_frames-1 )
    return;

  switch (mode) {
    case MODE_INT:
      intVal[framenumber+offset] = v.AsInt();
      break;
    case MODE_FLOAT:
      floatVal[framenumber+offset] = v.AsFloat();
      break;
    case MODE_BOOL:
      boolVal[framenumber+offset] = v.AsBool();
      break;
    case MODE_STRING:
      stringVal[framenumber+offset] = v.AsString("");
      break;
  }
}

// Get the value of a frame.
AVSValue ConditionalReader::GetFrameValue(int framenumber) {
  framenumber = clamp(framenumber, 0, vi.num_frames-1);

  switch (mode) {
    case MODE_INT:
      return AVSValue(intVal[framenumber]);

    case MODE_FLOAT:
      return AVSValue(floatVal[framenumber]);

    case MODE_BOOL:
      return AVSValue(boolVal[framenumber]);

    case MODE_STRING:
      return AVSValue(stringVal[framenumber]);

  }
  return AVSValue(0);
}

// Destructor
ConditionalReader::~ConditionalReader(void)
{
  CleanUp();
}


void ConditionalReader::CleanUp(void)
{
  switch (mode) {
    case MODE_INT:
      delete[] intVal;
      break;
    case MODE_FLOAT:
      delete[] floatVal;
      break;
    case MODE_BOOL:
      delete[] boolVal;
      break;
    case MODE_STRING:
      delete[] stringVal;

      //free the cached strings
      for (StringCache* str = stringcache; str; ) {
        StringCache* curr = str;
        free(str->string);
        str = str->next;
        delete curr;
      }
      stringcache = 0;

      break;
  }
  mode = MODE_UNKNOWN;
}


void ConditionalReader::ThrowLine(const char* err, int line, IScriptEnvironment* env) {
  env->ThrowError(err, line);
}


PVideoFrame __stdcall ConditionalReader::GetFrame(int n, IScriptEnvironment* env_)
{
  AVSValue v = GetFrameValue(n);

  InternalEnvironment* IEnv = GetAndRevealCamouflagedEnv(env_);
  IScriptEnvironment* env = static_cast<IScriptEnvironment*>(IEnv);

  std::unique_ptr<GlobalVarFrame> var_frame;

  AVSValue child_val = child;

  if (!local) {
    env->SetGlobalVar(variableNameFixed, v);
  }
  else {
    // Neo's default, correct but incompatible with previous Avisynth versions
    var_frame = std::unique_ptr<GlobalVarFrame>(new GlobalVarFrame(IEnv)); // allocate new frame
    env->SetGlobalVar(variableNameFixed, v);
  }


  PVideoFrame src = child->GetFrame(n,env);

  if (show) {
    AVSValue v2 = env->Invoke("String", v);
    env->MakeWritable(&src);
    env->ApplyMessage(&src, vi, v2.AsString(""), vi.width/2, 0xa0a0a0, 0, 0);
  }
  return src;
}

int __stdcall ConditionalReader::SetCacheHints(int cachehints, int frame_range)
{
  switch (cachehints)
  {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  case CACHE_GET_DEV_TYPE:
    return (child->GetVersion() >= 5) ? child->SetCacheHints(CACHE_GET_DEV_TYPE, 0) : 0;
  }
  return 0;  // We do not pass cache requests upwards.
}



AVSValue __cdecl ConditionalReader::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  const bool runtime_local_default = false; // Avisynth compatibility: false, Neo: true.

  return new ConditionalReader(args[0].AsClip(), args[1].AsString(""), args[2].AsString("Conditional") , args[3].AsBool(false), args[4].AsString(""), args[5].AsBool(runtime_local_default), args[6].AsBool(false), env);
}


// Write ------------------------------------------------


static const char EMPTY[]  = "";
static const char AplusT[] = "a+t";
static const char WplusT[] = "w+t";


Write::Write(PClip _child, const char* _filename, AVSValue args, int _linecheck, bool _append, bool _flush, bool _local, bool _utf8, IScriptEnvironment* env_) :
  GenericVideoFilter(_child), linecheck(_linecheck), flush(_flush), append(_append), local(_local),
  script_utf8(GetAndRevealCamouflagedEnv(env_)->GetScriptUtf8()), utf8(_utf8), arglist(0)
{
  InternalEnvironment* IEnv = GetAndRevealCamouflagedEnv(env_);
  IScriptEnvironment* env = static_cast<IScriptEnvironment*>(IEnv);

  // Absolute path: with flush=true the file is reopened at each frame, when the current directory
  // may be another one (Import sets it to the script's folder only while the script is parsed).
  // The file need not exist yet (realpath required it, so a new file stayed relative).
#ifdef AVS_WINDOWS
  if (utf8) {
    auto wname = Utf8ToWideChar(_filename);
    DWORD len = GetFullPathNameW(wname.get(), 0, NULL, NULL); // with the terminating zero
    std::wstring full(len, L'\0');
    if (len == 0 || GetFullPathNameW(wname.get(), len, &full[0], NULL) >= len)
      env->ThrowError("Write: invalid file name '%s'.", MsgName(_filename, utf8).c_str());
    filename = WideCharToUtf8(full.c_str()).get();
  }
  else {
    DWORD len = GetFullPathNameA(_filename, 0, NULL, NULL); // with the terminating zero
    std::string full(len, '\0');
    if (len == 0 || GetFullPathNameA(_filename, len, &full[0], NULL) >= len)
      env->ThrowError("Write: invalid file name '%s'.", MsgName(_filename, utf8).c_str());
    full.resize(strlen(full.c_str()));
    filename = full;
  }
#else
  {
    // As GetFullPathName: "." and ".." are folded in the text (lexically_normal), the folders need not exist.
    // fs::absolute only prepends the current directory, "nodir/../x" could not be opened then.
    std::error_code ec;
    fs::path full = fs::absolute(fs::path(_filename), ec);
    if (ec || full.empty())
      env->ThrowError("Write: invalid file name '%s'.", MsgName(_filename, utf8).c_str());
    filename = full.lexically_normal().string();
  }
#endif

  fout = OpenNamedFile(filename.c_str(), append ? AplusT : WplusT, utf8); //append or purge file
  if (!fout) env->ThrowError("Write: File '%s' cannot be opened.", MsgName(filename.c_str(), utf8).c_str());

  if (flush) fclose(fout);	//will be reopened in FileOut

  arrsize = args.ArraySize();

  arglist = new exp_res[arrsize];

  for (int i = 0; i < arrsize; i++) {
    arglist[i].expression = args[i];
    arglist[i].string = EMPTY;
  }

  if (linecheck != -1 && linecheck != -2)
    return;

  AVSValue prev_last;
  AVSValue prev_current_frame;
  std::unique_ptr<GlobalVarFrame> var_frame;

  AVSValue child_val = child;

  if (!local) {
    prev_last = env->GetVarDef("last");  // Store previous last
    prev_current_frame = env->GetVarDef("current_frame");  // Store previous current_frame
    env->SetVar("last", child_val);       // Set implicit last
    env->SetVar("current_frame", (AVSValue)linecheck);  // special -1 or -2
  }
  else {
    // Neo's default, correct but incompatible with previous Avisynth versions
    var_frame = std::unique_ptr<GlobalVarFrame>(new GlobalVarFrame(IEnv)); // allocate new frame
    env->SetGlobalVar("last", child_val);       // Set explicit last
    env->SetGlobalVar("current_frame", (AVSValue)linecheck);  // special -1 or -2
  }

  Write::DoEval(env); // at both write at start and write at end

  if (linecheck == -1) { //write at start
    Write::FileOut(env, AplusT);
  }

  if (!local) {
    env->SetVar("last", prev_last);       // Restore implicit last
    env->SetVar("current_frame", prev_current_frame);       // Restore current_frame
  }
}

PVideoFrame __stdcall Write::GetFrame(int n, IScriptEnvironment* env_) {

  //changed to call write AFTER the child->GetFrame

  InternalEnvironment* IEnv = GetAndRevealCamouflagedEnv(env_);
  IScriptEnvironment* env = static_cast<IScriptEnvironment*>(IEnv);

  PVideoFrame tmpframe = child->GetFrame(n, env);

  if (linecheck < 0) return tmpframe;	//do nothing here when writing only start or end

  AVSValue prev_last;
  AVSValue prev_current_frame;
  std::unique_ptr<GlobalVarFrame> var_frame;

  AVSValue child_val = child;

  if (!local) {
    prev_last = env->GetVarDef("last");  // Store previous last
    prev_current_frame = env->GetVarDef("current_frame");  // Store previous current_frame
    env->SetVar("last", (AVSValue)child_val);       // Set implicit last
    env->SetVar("current_frame", (AVSValue)n);  // Set frame to be tested by the conditional filters.
  }
  else {
    // Neo's default, correct but incompatible with previous Avisynth versions
    var_frame = std::unique_ptr<GlobalVarFrame>(new GlobalVarFrame(IEnv)); // allocate new frame
    env->SetGlobalVar("last", child_val);       // Set implicit last (to avoid recursive stack calls?)
    env->SetGlobalVar("current_frame", (AVSValue)n);  // Set frame to be tested by the conditional filters.
  }

  {
    std::lock_guard<std::mutex> lock(write_mutex);
    if (Write::DoEval(env)) {
      Write::FileOut(env, AplusT);
    }
  }

  if (!local) {
    env->SetVar("last", prev_last);       // Restore implicit last
    env->SetVar("current_frame", prev_current_frame);       // Restore current_frame
  }

  return tmpframe;

};

Write::~Write(void) {
  if (linecheck == -2) {	//write at end
    Write::FileOut(0, append ? AplusT : WplusT); // Allow for retruncating at actual end
  }
  if (!flush) fclose(fout);

  delete[] arglist;
};

void Write::FileOut(IScriptEnvironment* env, const char* mode) {
  int i;
  if (flush) {
    fout = OpenNamedFile(filename.c_str(), mode, utf8);
    if (!fout) {
      if (env) env->ThrowError("Write: File '%s' cannot be opened.", MsgName(filename.c_str(), utf8).c_str());
      return;
    }
  }
  for (i= ( (linecheck==1) ? 1 : 0) ; i<arrsize; i++ ) {
    fputs(arglist[i].string, fout);
  }
  fputs("\n", fout);
  if (flush) {
    fclose(fout);
  }
}

// Eval with the UTF-8 script flag stored at construction (GetFrame runs outside the call that made us)
AVSValue Write::EvalText(IScriptEnvironment* env, const AVSValue& expr) {
  AVSValue result;
  if (!GetAndRevealCamouflagedEnv(env)->Invoke_(&result, AVSValue(), "Eval", nullptr, expr, nullptr, script_utf8 ? 1 : 0))
    env->ThrowError("Write: Eval not found");
  return result;
}

bool Write::DoEval( IScriptEnvironment* env) {
  bool keep_this_line = true;
  int i;
  AVSValue expr;
  AVSValue result;

  for (i=0; i<arrsize; i++) {
    expr = arglist[i].expression;

    if ( (linecheck==1) && (i==0)) {
      try {
        if (expr.IsFunction()) {
          result = env->Invoke3(child, expr.AsFunction(), AVSValue(nullptr, 0));
        }
        else {
          expr = expr.AsString(EMPTY);
          result = EvalText(env, expr);
        }
        if (!result.AsBool(true)) {
          keep_this_line = false;
          break;
        }
      } catch (const AvisynthError&) {
//				env->ThrowError("Write: Can't eval linecheck expression!"); // results in KEEPING the line
      }
    } else {
      try {
        if (expr.IsFunction()) {
          result = env->Invoke3(child, expr.AsFunction(), AVSValue(nullptr, 0));
        }
        else {
          expr = expr.AsString(EMPTY);
          result = EvalText(env, expr);
        }
        result = env->Invoke("string",result);	//convert all results to a string
        arglist[i].string = result.AsString(EMPTY);
      } catch (const AvisynthError &error) {
        arglist[i].string = env->SaveString(error.msg);
      }
    }
  }
  return keep_this_line;
}

int __stdcall Write::SetCacheHints(int cachehints, int frame_range)
{
  switch (cachehints)
  {
  case CACHE_GET_MTMODE:
    // Not MT_SERIALIZED: that locks GetFrame with the child call, the chain before Write would run on
    // one thread at a time under Prefetch. The expressions and the file are locked in GetFrame.
    return MT_NICE_FILTER;
  }
  return 0;  // We do not pass cache requests upwards.
}

AVSValue __cdecl Write::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  bool runtime_local_default = false;
  // Param 2: string/function or array of strings/functions
  if (args[2].IsFunction() || (args[2].IsArray() && args[2].ArraySize() > 0 && args[2][0].IsFunction()))
    runtime_local_default = true;
  // Avisynth compatibility: false, Neo: true. functions are legacy Neo

  return new Write(args[0].AsClip(), args[1].AsString(EMPTY), args[2], 0, args[3].AsBool(true),args[4].AsBool(true), args[5].AsBool(runtime_local_default), args[6].AsBool(false), env);
}

AVSValue __cdecl Write::Create_If(AVSValue args, void*, IScriptEnvironment* env)
{
  bool runtime_local_default = false;
  // Param 2: string/function or array of strings/functions
  if (args[2].IsFunction() || (args[2].IsArray() && args[2].ArraySize() > 0 && args[2][0].IsFunction()))
    runtime_local_default = true;
  // Avisynth compatibility: false, Neo: true. functions are legacy Neo

  return new Write(args[0].AsClip(), args[1].AsString(EMPTY), args[2], 1, args[3].AsBool(true),args[4].AsBool(true), args[5].AsBool(runtime_local_default), args[6].AsBool(false), env);
}

AVSValue __cdecl Write::Create_Start(AVSValue args, void*, IScriptEnvironment* env)
{
  bool runtime_local_default = false;
  // Param 2: string/function or array of strings/functions
  /*if (args[2].IsFunction() || (args[2].IsArray() && args[2].ArraySize() > 0 && args[2][0].IsFunction()))
    runtime_local_default = true;
  */
  // Avisynth compatibility: false, Neo: also false as of 2020.03.28

  return new Write(args[0].AsClip(), args[1].AsString(EMPTY), args[2], -1, args[3].AsBool(false), true, args[4].AsBool(runtime_local_default), args[5].AsBool(false), env);
}

AVSValue __cdecl Write::Create_End(AVSValue args, void*, IScriptEnvironment* env)
{
  bool runtime_local_default = false;
  // Param 2: string/function or array of strings/functions
  /*
  if (args[2].IsFunction() || (args[2].IsArray() && args[2].ArraySize() > 0 && args[2][0].IsFunction()))
    runtime_local_default = true;
  */
  // Avisynth compatibility: false, Neo: also false as of 2020.03.28

  return new Write(args[0].AsClip(), args[1].AsString(EMPTY), args[2], -2, args[3].AsBool(true), true, args[4].AsBool(runtime_local_default), args[5].AsBool(false), env);
}


UseVar::UseVar(PClip _child, AVSValue vars, IScriptEnvironment* env)
   : GenericVideoFilter(_child)
{
   vars_.resize(vars.ArraySize());
   for (int i = 0; i < vars.ArraySize(); ++i) {
      auto name = vars_[i].name = vars[i].AsString();
      if (!env->GetVarTry(name, &vars_[i].val)) {
        env->ThrowError("UseVar: No variable named %s", name);
      }
   }
}

UseVar::~UseVar() { }

PVideoFrame __stdcall UseVar::GetFrame(int n, IScriptEnvironment* env_)
{
  InternalEnvironment* IEnv = GetAndRevealCamouflagedEnv(env_);
  IScriptEnvironment* env = static_cast<IScriptEnvironment*>(IEnv);

  GlobalVarFrame var_frame(IEnv); // allocate new frame

   // set variables
   for (int i = 0; i < (int)vars_.size(); ++i) {
      env->SetGlobalVar(vars_[i].name, vars_[i].val);
   }

   return child->GetFrame(n, env);
}

int __stdcall UseVar::SetCacheHints(int cachehints, int frame_range) {
  switch (cachehints)
  {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  case CACHE_GET_DEV_TYPE:
    return (child->GetVersion() >= 5) ? child->SetCacheHints(CACHE_GET_DEV_TYPE, 0) : 0;
  }
  return 0;  // We do not pass cache requests upwards.
}

AVSValue __cdecl UseVar::Create(AVSValue args, void* user_data, IScriptEnvironment* env)
{
   return new UseVar(args[0].AsClip(), args[1], env);
}

#define W_DIVISOR 5  // Width divisor for onscreen messages


// Avisynth+ frame property support
//**************************************************
// propSet, propSetInt, propSetFloat, propSetString

SetProperty::SetProperty(PClip _child, const char* name, const AVSValue& value, const int kind,
  const int mode, IScriptEnvironment* env)
  : GenericVideoFilter(_child)
  , name(name)
  , value(value)
  , kind(kind)
  , append_mode(mode)
{ }

SetProperty::~SetProperty() { }

PVideoFrame __stdcall SetProperty::GetFrame(int n, IScriptEnvironment* env)
{
  // parameter type to set, comes different for each script function version
  int propType = kind;

  // 0: auto by result type
  // 1: integer from function
  // 2: float from function
  // 3: char (null terminated data) from function
  // 4: array from function (all elements have the same type)
  // 5: clip from function
  // 10: integer from direct
  // 11: float from direct
  // 12: string from direct
  // 13: array from direct (all elements have the same type)
  // 14: clip from direct

  AVSValue result;
  const char* error_msg = nullptr;
  if (value.IsFunction()) {
    PFunction func = value.AsFunction();
    try {
      const AVSValue empty_args_array = AVSValue(nullptr, 0); // invoke's parameter is const AVSValue&, don't do it inline.
      result = env->Invoke3(child, func, empty_args_array);
    }
    catch (IScriptEnvironment::NotFound) {
      error_msg = env->Sprintf("AddProperties: Invalid function parameter type '%s'(%s)\n"
        "Function should have no argument",
        func->GetDefinition()->param_types, func->ToString(env));
    }
    catch (const AvisynthError& error) {
      error_msg = env->Sprintf("%s\nAddProperties: Error in %s",
        error.msg, func->ToString(env));
    }
  }
  else {
    // direct input
    result = value;
    propType = 0; // autodetect type
  }

  PVideoFrame frame = child->GetFrame(n, env);

  if (error_msg) {
    env->MakeWritable(&frame);
    env->ApplyMessage(&frame, vi, error_msg, vi.width / W_DIVISOR, 0xa0a0a0, 0, 0);
    return frame;
  }

/*
  usage:
   propSet("hello",1)
   ScriptClip("""propSetInt("frameluma",func(AverageLuma))""")
   ScriptClip("""propSet("frameluma2",AverageLuma)""")
   ScriptClip("""SubTitle(string(propGetInt("frameluma")))""")
  or
   ps = func(propSetterFunc) # make function object from function
   ScriptClip(ps) # pass function object to scriptclip
   ScriptClip(function[](clip c) { SubTitle(string(propGetInt("frameprop_demo")), y=20) })
   ScriptClip(function[](clip c) { SubTitle(string(propGetInt("frameprop_demo2")), y=40) })
   function propSetterFunc(Clip x) {
    x
    propSetInt("frameprop_demo", func(AverageLuma))
    propSetInt("frameprop_demo2", function[]() { current_frame })
  }
*/

  try {
    // check auto
    if (propType == 0) {
      // 'u'nset, 'i'nteger, 'f'loat, 's'string, 'c'lip, 'v'ideoframe, 'm'ethod };
      if (result.IsInt())
        propType = 1;
      else if (result.IsFloat())
        propType = 2;
      else if (result.IsString())
        propType = 3;
      else if (result.IsArray())
        propType = 4;
      else if (result.IsClip())
        propType = 5;
      else
        env->ThrowError("Invalid return type (Was a %s)", GetAVSTypeName(result));
    }

    // env->MakeWritable(&frame);
    // do we need this? Yes! better: MakePropertyWritable since V9 interface

    // Check setting a constant value to the same as it was before (int, float, string case)
    // We'd avoid even MakePropertyWritable and return a fully unaltered frame
    do {
      if (append_mode != AVSPropAppendMode::PROPAPPENDMODE_REPLACE) break; // only optimize replace
      if (propType != 1 && propType != 2 && propType != 3) break; // only optimize traditional types

      const AVSMap* avsmap_r = env->getFramePropsRO(frame);
      auto size = env->propNumElements(avsmap_r, name); // 1 if single item, >1 size of array, 0 if not exists
      if(size != 1) break; // no such property or property is an array

      char x = env->propGetType(avsmap_r, name);
      if (propType == 1 && x != 'i') break; // int does not match
      if (propType == 2 && x != 'f') break; // float does not match
      if (propType == 3 && x != 's') break; // string does not match
      
      if (propType == 1) {
        if (!result.IsInt()) break; // IsInt checks for Long as well
        auto val = env->propGetInt(avsmap_r, name, 0, nullptr);
        if (val == result.AsLong()) return frame; // value match -> return unaltered
        // v11: AsLong instead of AsInt
      } 
      else if (propType == 2) {
        if (!result.IsFloat()) break;
        auto val = env->propGetFloat(avsmap_r, name, 0, nullptr);
        if (val == result.AsFloat()) return frame; // value match -> return unaltered
        // memo: AsFloat returns double
      }
      else if (propType == 3) {
        if (!result.IsString()) break;
        const char* val_to_set = result.AsString();
        if (val_to_set == nullptr) break;
        auto length_to_set = strlen(val_to_set);
        auto length = env->propGetDataSize(avsmap_r, name, 0, nullptr);
        if (length != length_to_set) break; // different size
        const char* val_storage = env->propGetData(avsmap_r, name, 0, nullptr);
        if(std::memcmp(val_to_set, val_storage, length) == 0) return frame; // value match -> return unaltered
      }
      break;
    } while (0);

    env->MakePropertyWritable(&frame);
    AVSMap* avsmap = env->getFramePropsRW(frame);

    int res = 0;

    // special case: zero sized array -> entry deleted
    if (result.IsArray() && result.ArraySize() == 0)
      res = env->propDeleteKey(avsmap, name); // 0 is success
    else if (propType == 1 && result.IsInt()) // IsInt checks for Long as well
      res = env->propSetInt(avsmap, name, result.AsLong(), append_mode); // v11: AsLong instead of AsInt
    else if (propType == 2 && result.IsFloat())
      res = env->propSetFloat(avsmap, name, result.AsFloat(), append_mode);
    else if (propType == 3 && result.IsString())
    {
      const char* s = result.AsString(); // no need for SaveString, it has its own storage
      // assume string: AVSPropDataTypeHint::DATATYPEHINT_UTF8
      res = env->propSetDataH(avsmap, name, s, -1, AVSPropDataTypeHint::PROPDATATYPEHINT_UTF8, append_mode); // -1: auto string length
      // test res = env->propSetDataH(avsmap, name, s, -1, AVSPropDataTypeHint::DATATYPEHINT_BINARY, append_mode);
    }
    else if (propType == 4 && result[0].IsInt())
    {
      int size = result.ArraySize();
      std::vector<int64_t> int64array(size); // avs can do int only, temporary array needed
      for (int i = 0; i < size; i++) {
        if (!result[i].IsInt()) // IsInt checks for Long as well
          env->ThrowError("Wrong data type in property '%s': all array elements should be the same (integer) type", name);
        int64array[i] = result[i].AsLong(); // all elements should be int
      }
      res = env->propSetIntArray(avsmap, name, int64array.data(), size);
    }
    else if (propType == 4 && result[0].IsFloat())
    {
      int size = result.ArraySize();
      std::vector<double> d_array(size); // avs can do float only, temporary array needed
      for (int i = 0; i < size; i++) {
        if (!result[i].IsFloat())
          env->ThrowError("Wrong data type in property '%s': all array elements should be the same (float) type", name);
        d_array[i] = result[i].AsFloat(); // all elements should be float/double or int/long
      }
      res = env->propSetFloatArray(avsmap, name, d_array.data(), size);
    }
    else if (propType == 4 && result[0].IsString())
    {
      const int size = result.ArraySize();
      // no such api like propSetDataArray
      env->propDeleteKey(avsmap, name);
      for (int i = 0; i < size; i++) {
        if (!result[i].IsString())
          env->ThrowError("Wrong data type in property '%s': all array elements should be the same (string) type", name);
        // assume string: AVSPropDataTypeHint::DATATYPEHINT_UTF8
        res = env->propSetDataH(avsmap, name, result[i].AsString(), -1, AVSPropDataTypeHint::PROPDATATYPEHINT_UTF8, AVSPropAppendMode::PROPAPPENDMODE_APPEND); // all elements should be string
        if (res)
          break;
      }
    }
    else if (propType == 4 && result[0].IsClip())
    {
      int size = result.ArraySize();
      // no such api like propSetClipArray
      env->propDeleteKey(avsmap, name);
      for (int i = 0; i < size; i++) {
        if (!result[i].IsClip())
          env->ThrowError("Wrong data type in property '%s': all array elements should be the same (Clip) type", name);
        PClip clip = result[i].AsClip();
        res = env->propSetClip(avsmap, name, clip, AVSPropAppendMode::PROPAPPENDMODE_APPEND); // all elements should be Clip
        if (res)
          break;
      }
    }
    else if (propType == 5 && result.IsClip()) {
      PClip clp = result.AsClip();
      res = env->propSetClip(avsmap, name, clp, append_mode);
    }
    else
    {
      env->ThrowError("Wrong data type, property '%s' type is not %s", name, GetAVSTypeName(result));
    }

    if (res)
      env->ThrowError("error setting property '%s', error = %d", name, res); // fixme: res reasons
  }
  catch (const AvisynthError& error) {
    error_msg = env->Sprintf("propAdd: %s", error.msg);
  }

  if (error_msg) {
    env->MakeWritable(&frame);
    env->ApplyMessage(&frame, vi, error_msg, vi.width / W_DIVISOR, 0xa0a0a0, 0, 0);
  }

  return frame;
}

int __stdcall SetProperty::SetCacheHints(int cachehints, int frame_range)
{
  AVS_UNUSED(frame_range);
  switch (cachehints)
  {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  }
  return 0;  // We do not pass cache requests upwards.
}

AVSValue __cdecl SetProperty::Create(AVSValue args, void* user_data, IScriptEnvironment* env)
{
  const int kind = (int)(intptr_t)user_data;
  const int defaultMode = AVSPropAppendMode::PROPAPPENDMODE_REPLACE;

  int mode = AVSPropAppendMode::PROPAPPENDMODE_REPLACE;
  if (kind != 4 && kind != 13) // propSetArray and propSet(array) have no mode parameter
    mode = args[3].AsInt(defaultMode);

  /*
    paReplace = 0,
    paAppend = 1,
    paTouch = 2
  */
  return new SetProperty(args[0].AsClip(), args[1].AsString(), args[2], kind, mode, env);
}

//**************************************************
// helper for property name list

static bool PropNamesToArray(const char* filtername, AVSValue& _propNames, std::vector<std::string>& propNames, IScriptEnvironment* env)
{
  if (!_propNames.Defined())
    return false;
  const int size = _propNames.ArraySize();
  propNames.resize(size);
  for (int i = 0; i < size; i++) {
    const char* name = _propNames[i].AsString();
    if (name == nullptr || !*name)
      env->ThrowError("%s error: list contains empty name.", filtername);

    // Recognize 
    // - wildcards: "Myprops_*" or "ab*cd"
    // - regex with ^ $ delimiters

    std::string nameStr(name);
    // the frame holds it as _Range
    if (nameStr == "_ColorRange")
      nameStr = "_Range";

    // Check if it's already a regex
    if (nameStr.front() == '^' && nameStr.back() == '$') {
      try {
        std::regex re(nameStr);
      }
      catch (const std::regex_error&) {
        env->ThrowError("%s error: invalid regex string.", filtername);
      }
    }
    else {
      // Convert wildcard to regex
      if (nameStr.find('*') != std::string::npos) {
        nameStr = std::regex_replace(nameStr, std::regex("\\*"), ".*");
        // Add regex delimiters
        nameStr = "^" + nameStr + "$";
      }
      try {
        std::regex re(nameStr);
      }
      catch (const std::regex_error&) {
        env->ThrowError("%s error: invalid regex string while converting * wildcard.", filtername);
      }
    }
    propNames[i] = nameStr;
  }
  return true;
}

//**************************************************
// propDelete

DeleteProperty::DeleteProperty(PClip _child, AVSValue _propNames, IScriptEnvironment* env)
  : GenericVideoFilter(_child)
{ 
  propNames_defined = PropNamesToArray("propDelete", _propNames, propNames, env);
}

DeleteProperty::~DeleteProperty() { }

PVideoFrame __stdcall DeleteProperty::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame frame = child->GetFrame(n, env);

  // Erase only if needed
  const AVSMap* avsmap_test = env->getFramePropsRO(frame);
  if (0 == env->propNumKeys(avsmap_test))
    return frame;

  /*
    usage:
      propDelete("frameluma")
      propDelete(["_Matrix","prop2"])
  */

  env->MakePropertyWritable(&frame);

  AVSMap* avsmap = env->getFramePropsRW(frame);

  /*
  // ignore when property does not exist
  if (!res) {
    const char *error_msg = env->Sprintf("propDelete: error deleting property '%s'", name);
    env->ApplyMessage(&frame, vi, error_msg, vi.width / W_DIVISOR, 0xa0a0a0, 0, 0);
  }
  */
  // delete selected names
  // positive list
  for (auto& s : propNames) {
    const char* key = s.c_str();
    if (s.front() == '^' && s.back() == '$') {
      // positive regex list 
      const int numKeys = env->propNumKeys(avsmap);
      int index = 0;
      for (int i = 0; i < numKeys; i++) {
        const char* key = env->propGetKey(avsmap, index);
        if (std::regex_match(key, std::regex(s)))
          env->propDeleteKey(avsmap, key); // 0 is success, ignored, index does not change
        else
          index++; 
      }
    }
    else {
      env->propDeleteKey(avsmap, key); // 0 is success, ignored
    }
  }

  return frame;
}

int __stdcall DeleteProperty::SetCacheHints(int cachehints, int frame_range)
{
  AVS_UNUSED(frame_range);
  switch (cachehints)
  {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  }
  return 0;  // We do not pass cache requests upwards.
}

AVSValue __cdecl DeleteProperty::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  return new DeleteProperty(args[0].AsClip(), args[1], env);
}

//**************************************************
// propDelete

ClearProperties::ClearProperties(PClip _child, IScriptEnvironment* env)
  : GenericVideoFilter(_child)
{ }

ClearProperties::~ClearProperties() { }

PVideoFrame __stdcall ClearProperties::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame frame = child->GetFrame(n, env);

  /*
    usage:
      ScriptClip("""propClear()""")
  */

  // Erase only if needed
  const AVSMap* avsmap_test = env->getFramePropsRO(frame);
  if (0 != env->propNumKeys(avsmap_test)) {
    env->MakePropertyWritable(&frame);
    AVSMap* avsmap = env->getFramePropsRW(frame);
    env->clearMap(avsmap);
  }

  return frame;
}

int __stdcall ClearProperties::SetCacheHints(int cachehints, int frame_range)
{
  AVS_UNUSED(frame_range);
  switch (cachehints)
  {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  }
  return 0;  // We do not pass cache requests upwards.
}

AVSValue __cdecl ClearProperties::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  return new ClearProperties(args[0].AsClip(), env);
}

//**************************************************
// PropPassthrough — compatibility helper for old filters that predate frame properties

PropPassthrough::PropPassthrough(PClip _child, PClip _prop_src, IScriptEnvironment* env)
  : GenericVideoFilter(_child), prop_src(_prop_src)
{ }

PVideoFrame __stdcall PropPassthrough::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame out = child->GetFrame(n, env);
  // Self-healing: if the filter was updated to use NewVideoFrameP it will already
  // carry properties. In that case trust it and skip the copy.
  const AVSMap* out_map = env->getFramePropsRO(out);
  if (env->propNumKeys(out_map) > 0)
    return out;
  PVideoFrame src = prop_src->GetFrame(n, env);
  env->MakePropertyWritable(&out);
  env->copyFrameProps(src, out);
  return out;
}

int __stdcall PropPassthrough::SetCacheHints(int cachehints, int frame_range)
{
  AVS_UNUSED(frame_range);
  switch (cachehints)
  {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  }
  return 0;
}

//**************************************************
// propCopy

CopyProperties::CopyProperties(PClip _child, PClip _child2, bool _merge, AVSValue _propNames, bool _exclude, IScriptEnvironment* env)
  : GenericVideoFilter(_child), child2(_child2), merge(_merge), exclude(_exclude)
{ 
  propNames_defined = PropNamesToArray("propCopy", _propNames, propNames, env);
}

CopyProperties::~CopyProperties() { }

AVSValue __cdecl CopyProperties::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  const bool merge = args[2].AsBool(false);
  const bool exclude = args[4].AsBool(false);
  return new CopyProperties(args[0].AsClip(), args[1].AsClip(), merge, args[3], exclude, env);
}

int __stdcall CopyProperties::SetCacheHints(int cachehints, int frame_range)
{
  AVS_UNUSED(frame_range);
  switch (cachehints)
  {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  }
  return 0;  // We do not pass cache requests upwards.
}

static void CopyOneFrameProp(const char* key, AVSMap* mapv, const AVSMap* avsmap_from, IScriptEnvironment* env)
{
  const int numElements = env->propNumElements(avsmap_from, key);
  char propType = env->propGetType(avsmap_from, key);
  int error;

  // int and float (int64 and double) supports array get set
  if (propType == AVSPropTypes::PROPTYPE_INT) {
    auto srcval = env->propGetIntArray(avsmap_from, key, &error);
    env->propSetIntArray(mapv, key, srcval, numElements);
  }
  else if (propType == AVSPropTypes::PROPTYPE_FLOAT) {
    auto srcval = env->propGetFloatArray(avsmap_from, key, &error);
    env->propSetFloatArray(mapv, key, srcval, numElements);
  }
  else {
    // assumes the property is cleared beforehand

    // frame, clip and data (string)
    if (propType == AVSPropTypes::PROPTYPE_FRAME) {
      for (int index = 0; index < numElements; index++) {
        auto src = env->propGetFrame(avsmap_from, key, index, &error);
        env->propSetFrame(mapv, key, src, AVSPropAppendMode::PROPAPPENDMODE_APPEND);
      }
    }
    else if (propType == AVSPropTypes::PROPTYPE_CLIP) {
      for (int index = 0; index < numElements; index++) {
        auto src = env->propGetClip(avsmap_from, key, index, &error);
        env->propSetClip(mapv, key, src, AVSPropAppendMode::PROPAPPENDMODE_APPEND);
      }
    }
    else if (propType == AVSPropTypes::PROPTYPE_DATA) {
      for (int index = 0; index < numElements; index++) {
        // string, byte array in general
        auto src = env->propGetData(avsmap_from, key, index, &error);
        auto size = env->propGetDataSize(avsmap_from, key, index, &error);
        auto typehint = env->propGetDataTypeHint(avsmap_from, key, index, &error); // v11
        env->propSetDataH(mapv, key, src, size, typehint, AVSPropAppendMode::PROPAPPENDMODE_APPEND);
      }
    }
  }
}

PVideoFrame __stdcall CopyProperties::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame frame = child->GetFrame(n, env);
  PVideoFrame frame2 = child2->GetFrame(n, env);

  const AVSMap* avsmap_from = env->getFramePropsRO(frame2);
  const int propNum = env->propNumKeys(avsmap_from);

  if (0 == propNum) {
    // source has no properties at all
    if (!merge) {
      // exact copy: make target empty as well.
      // Erase only if needed
      const AVSMap* avsmap_to_test = env->getFramePropsRO(frame);
      if (0 != env->propNumKeys(avsmap_to_test)) {
        env->MakePropertyWritable(&frame);
        AVSMap* avsmap_to = env->getFramePropsRW(frame);
        env->clearMap(avsmap_to);
      }
    }
    // source has no properties
    return frame;
  }

  env->MakePropertyWritable(&frame);

  if (!merge) {
    // exact copy
    if (!propNames_defined)
      env->copyFrameProps(frame2, frame);
    else {
      // copy only selected / not excluded names
      AVSMap* mapv = env->getFramePropsRW(frame);
      env->clearMap(mapv); // clear all
      if (!exclude) {
        // positive list
        for (auto& s : propNames) {
          const char* key = s.c_str();
          if (s.front() == '^' && s.back() == '$') {
            // positive regex list 
            const int numKeys = env->propNumKeys(avsmap_from);
            for (int i = 0; i < numKeys; i++) {
              const char* key = env->propGetKey(avsmap_from, i);
              if (std::regex_match(key, std::regex(s))) {
                // regex match -> copy
                CopyOneFrameProp(key, mapv, avsmap_from, env);
              }
            }
          }
          else {
            CopyOneFrameProp(key, mapv, avsmap_from, env);
          }
        }
      }
      else {
        // negative list
        const int numKeys = env->propNumKeys(avsmap_from);
        for (int i = 0; i < numKeys; i++) {
          const char* key = env->propGetKey(avsmap_from, i);
          bool matchFound = false;
          for (auto& s : propNames) {
            if (s.front() == '^' && s.back() == '$') {
              // negative regex list
              if (std::regex_match(key, std::regex(s))) {
                matchFound = true;
                break;
              }
            }
            else if (s == key) {
              matchFound = true;
              break;
            }
          }
          if (!matchFound) {
            // not in negative list -> copy
            CopyOneFrameProp(key, mapv, avsmap_from, env);
          }
        }
      }
    }
    return frame;
  }

  // merge
  AVSMap* mapv = env->getFramePropsRW(frame);

  // add from source, replace if needed
  const int numKeys = env->propNumKeys(avsmap_from);
  for (int i = 0; i < numKeys; i++) {
    const char* key = env->propGetKey(avsmap_from, i);
    // merge if no list specified or name is in the list

    bool need_copy = true;

    if (propNames_defined) {
      need_copy = false;
      for (const auto& s : propNames) {
        if (s.front() == '^' && s.back() == '$') {
          // regex match
          if (std::regex_match(key, std::regex(s))) {
            need_copy = true;
            break;
          }
        }
        else if (s == key) {
          // plain string match
          need_copy = true;
          break;
        }
      }
      if (exclude) {
        need_copy = !need_copy;
      }
    }

    if(need_copy) {
      env->propDeleteKey(mapv, key); // delete if existed
      CopyOneFrameProp(key, mapv, avsmap_from, env);
    }
  }

  return frame;
}

//**************************************************
// propShow

ShowProperties::ShowProperties(PClip _child, int size, bool showtype, 
  const char *_font, int _text_color, int _halo_color, bool _bold,
  int _x, int _y, int _align, AVSValue _propNames, IScriptEnvironment* env)
  : GenericVideoFilter(_child), size(size), showtype(showtype),
  fontname(_font), textcolor(_text_color), halocolor(_halo_color), bold(_bold),
  x(_x), y(_y), align(_align)
{
  propNames_defined = PropNamesToArray("propShow", _propNames, propNames, env);
}

ShowProperties::~ShowProperties() { }

PVideoFrame __stdcall ShowProperties::GetFrame(int n, IScriptEnvironment* env)
{
  PVideoFrame frame = child->GetFrame(n, env);

  const AVSMap* avsmap = env->getFramePropsRO(frame);

  const int propNum = env->propNumKeys(avsmap);

  if (0 == propNum)
    return frame;

  std::stringstream ss;
  if (!propNames_defined) // no header displayed if filter is given
    ss << "Number of keys = " << std::to_string(propNum) << std::endl;

  for (int index = 0; index < propNum; index++) {
    const char* propName = env->propGetKey(avsmap, index);

    bool display = true;
    if (propNames_defined) {
      display = false;
      for (const auto& s : propNames) {
        if (s.front() == '^' && s.back() == '$') {
          // regex match
          if (std::regex_match(propName, std::regex(s))) {
            display = true;
            break;
          }
        }
        else if (s == propName) {
          // plain string match
          display = true;
          break;
        }
      }
    }

    if (display) {
      std::string propName_s = propName;

      const char propType = env->propGetType(avsmap, propName);
      ss << propName;
      if (showtype)
        ss << " (" << propType << ")";
      ss << " = ";

      const int propNumElements = env->propNumElements(avsmap, propName);

      int error;

      if (propType == 'u') {
        // unSet: undefined value
        ss << "<unset!>";
      }
      else if (propType == 'i') {
        if (propNumElements > 1)
          ss << "[";
        const int64_t* arr = env->propGetIntArray(avsmap, propName, &error);
        for (int i = 0; i < propNumElements; ++i) {
          ss << std::to_string(arr[i]);
          if (i < propNumElements - 1)
            ss << ", ";
        }
        if (propNumElements > 1)
          ss << "]";

        if (propName_s == "_Range") {
          ss << " = ";
          switch (arr[0]) {
          case ColorRange_e::AVS_RANGE_LIMITED: ss << "limited"; break;
          case ColorRange_e::AVS_RANGE_FULL: ss << "full"; break;
          }
          ss << " (_ColorRange = " << std::to_string(range_value_flip(arr[0])) << ")";
        }
        else if (propName_s == "_Matrix") {
          ss << " = ";
          switch (arr[0]) {
          case Matrix_e::AVS_MATRIX_RGB: ss << "rgb"; break;
          case Matrix_e::AVS_MATRIX_BT709: ss << "709"; break;
          case Matrix_e::AVS_MATRIX_UNSPECIFIED: ss << "unspec"; break;
          case Matrix_e::AVS_MATRIX_ST170_M: ss << "170m"; break;
          case Matrix_e::AVS_MATRIX_ST240_M: ss << "240m"; break;
          case Matrix_e::AVS_MATRIX_BT470_BG: ss << "470bg (601)"; break;
          case Matrix_e::AVS_MATRIX_BT470_M: ss << "470m (fcc)"; break;
          case Matrix_e::AVS_MATRIX_YCGCO: ss << "YCgCo"; break;
          case Matrix_e::AVS_MATRIX_BT2020_NCL: ss << "2020ncl (2020)"; break;
          case Matrix_e::AVS_MATRIX_BT2020_CL: ss << "2020cl"; break;
          case Matrix_e::AVS_MATRIX_CHROMATICITY_DERIVED_CL: ss << "chromacl"; break;
          case Matrix_e::AVS_MATRIX_CHROMATICITY_DERIVED_NCL: ss << "chromancl"; break;
          case Matrix_e::AVS_MATRIX_ICTCP: ss << "ictcp"; break;
          case Matrix_e::AVS_MATRIX_AVERAGE: ss << "AVERAGE-Legacy Avisynth"; break;
          }
        }
        else if (propName_s == "_ChromaLocation") {
          ss << " = ";
          switch (arr[0]) {
          case ChromaLocation_e::AVS_CHROMA_LEFT: ss << "left (mpeg2)"; break;
          case ChromaLocation_e::AVS_CHROMA_CENTER: ss << "center (mpeg1, jpeg)"; break;
          case ChromaLocation_e::AVS_CHROMA_TOP_LEFT: ss << "top_left"; break;
          case ChromaLocation_e::AVS_CHROMA_TOP: ss << "top"; break;
          case ChromaLocation_e::AVS_CHROMA_BOTTOM_LEFT: ss << "bottom_left"; break;
          case ChromaLocation_e::AVS_CHROMA_BOTTOM: ss << "bottom"; break;
          case ChromaLocation_e::AVS_CHROMA_DV: ss << "dv-Legacy Avisynth"; break;
          }
        }
      }
      else if (propType == 'f') {
        if (propNumElements > 1)
          ss << "[";
        const double* arr = env->propGetFloatArray(avsmap, propName, &error);
        for (int i = 0; i < propNumElements; ++i) {
          ss << double_to_string(arr[i]); // shortest exact form, like Format; locale independent
          if (i < propNumElements - 1)
            ss << ", ";
        }
        if (propNumElements > 1)
          ss << "]";
      }
      else if (propType == 's') {
        if (propNumElements > 1)
          ss << "[";
        for (int i = 0; i < propNumElements; ++i) {
          const char* s = env->propGetData(avsmap, propName, i, &error);
          const int type = env->propGetDataTypeHint(avsmap, propName, i, &error);
          if (type == AVSPropDataTypeHint::PROPDATATYPEHINT_BINARY)
          {
            auto len = env->propGetDataSize(avsmap, propName, i, &error);
            ss << "Data length=" << len << ": [";
            // print up to 16 comma separated bytes in HEX, ... at the end if there are more.
            int count = std::min(len, 16);
            for (int i = 0; i < count; ++i) {
              if (i > 0) ss << ",";
              ss << std::uppercase << std::hex << std::setw(2) << std::setfill('0') << (static_cast<unsigned int>(s[i]) & 0xFF);
            }
            if (len > 16) ss << "...";
            ss << "]";
          }
          else
          {
            // AVSPropDataTypeHint::DATATYPEHINT_UTF8 and AVSPropDataTypeHint::DATATYPEHINT_UNKNOWN
            // suppose string
            ss << "\"" << s << "\"";
          }
          if (i < propNumElements - 1)
            ss << ", ";
        }
        if (propNumElements > 1)
          ss << "]";
      }
      else {
        ss << "<cannot display!>";
      }
      ss << std::endl;
    }
  }

  std::string t = ss.str();
  const char* text = t.c_str();
  AVSValue args[10] = { child, text, size, fontname, textcolor, halocolor, bold, x, y, align };
  const char* argnames[10] = { 0, 0, "size", "font", "text_color", "halo_color", "bold", "x", "y", "align" };
  PClip child2 = env->Invoke("Text", AVSValue(args, 10), argnames).AsClip();
  frame = child2->GetFrame(n, env);

  return frame;
}

int __stdcall ShowProperties::SetCacheHints(int cachehints, int frame_range)
{
  AVS_UNUSED(frame_range);
  switch (cachehints)
  {
  case CACHE_GET_MTMODE:
    return MT_NICE_FILTER;
  }
  return 0;  // We do not pass cache requests upwards.
}

AVSValue __cdecl ShowProperties::Create(AVSValue args, void*, IScriptEnvironment* env)
{
  check_float_params(args, "propShow", { { 7, "x" }, { 8, "y" } }, env);
  // 0   1        2       3         4             5        6     7   8     9       10
  // c[size]i[showtype]b[font]s[text_color]i[halo_color]i[bold]b[x]f[y]f[align]i[props]s+

  PClip clip = args[0].AsClip();

  const int size = args[1].AsInt(16);
  const bool showtype = args[2].AsBool(false);
  const char* font = args[3].AsString("Terminus");
  const int text_color = args[4].AsInt(0xFFFF00);
  const int halo_color = args[5].AsInt(0);
  const bool bold = args[6].AsBool(false);

  const int align = args[9].AsInt(7); // default top left

  const int info_default_x = 0; // subtitle: 8, Info: 4
  const int PIXEL_MUL_FACTOR = 1; // like "Text"
  // similar to SubTitle/FilterInfo.Create
  int defx, defy;
  bool x_center = false;
  bool y_center = false;

  switch (align) {
  case 1: case 4: case 7: defx = 8; break;
  case 2: case 5: case 8:
    defx = 0; // n/a if not set later
    x_center = true;
    break;
  case 3: case 6: case 9: defx = clip->GetVideoInfo().width - info_default_x; break; // subtitle: 8, Info: 4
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

  const bool isXdefined = args[7].Defined();
  const bool isYdefined = args[8].Defined();

  int x = int(args[7].AsDblDef(defx) * PIXEL_MUL_FACTOR + 0.5);
  int y = int(args[8].AsDblDef(defy) * PIXEL_MUL_FACTOR + 0.5);

  if (!isXdefined && x_center)
    x = (clip->GetVideoInfo().width >> 1) * PIXEL_MUL_FACTOR;

  if (!isYdefined && y_center)
    y = (clip->GetVideoInfo().height >> 1) * PIXEL_MUL_FACTOR;


  if ((align < 1) || (align > 9))
    env->ThrowError("propShow: Align values are 1 - 9 mapped to your numeric pad");

  return new ShowProperties(clip, size, showtype, font, text_color, halo_color, bold, x, y, align, args[10], env);
}
