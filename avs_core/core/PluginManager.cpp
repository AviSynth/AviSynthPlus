#include "PluginManager.h"
#include <avisynth.h>
#include <cstring>
#include <memory>
#include <unordered_set>
#include <avisynth_c.h>
#include "strings.h"
#include "InternalEnvironment.h"
#include <cassert>
#include "function.h"
#include <avs/filesystem.h>

#ifdef AVS_WINDOWS
  #include <avs/win.h>
#else
  #include <avs/posix.h>
#endif

#include <algorithm>
#if defined(AVS_HAIKU)
#include <FindDirectory.h> // find_path, B_FIND_PATH_IMAGE_PATH; B_APP_IMAGE_SYMBOL via its image.h
#endif
#include "parser/script.h"
#include "parser/expression.h" // TODO we only need FunctionInstance from here

typedef const char* (__stdcall *AvisynthPluginInit3Func)(IScriptEnvironment* env, const AVS_Linkage* const vectors);
typedef const char* (__stdcall *AvisynthPluginInit2Func)(IScriptEnvironment_Avs25* env);
typedef const char* (AVSC_CC *AvisynthCPluginInitFunc)(AVS_ScriptEnvironment* env);

#ifdef AVS_WINDOWS // only Windows has a registry we care about
  const char RegAvisynthKey[] = "Software\\Avisynth";
  #if defined (AVS_WINDOWS_X86)
    #if defined (__GNUC__)
      const char RegPluginDirPlus_GCC[] = "PluginDir+GCC";
      #if defined(X86_32)
        #define GCC_WIN32
      #endif // X86_32
    #endif // __GNUC__
  #endif // AVS_WINDOWS_X86
  const char RegPluginDirClassic[] = "PluginDir2_5";
  const char RegPluginDirPlus[] = "PluginDir+";
#endif // AVS_WINDOWS

#ifdef AVS_POSIX
#include <dlfcn.h>
// Redifining these is easier than adding several ifdefs.
#define HMODULE void*
#define FreeLibrary dlclose
#if defined(AVS_MACOS) || defined(AVS_BSD)
#include <sys/syslimits.h>
#endif
#endif

#ifdef AVS_MACOS
#include <mach-o/dyld.h>
#endif

/*
---------------------------------------------------------------------------------
---------------------------------------------------------------------------------
                                 Static helpers
---------------------------------------------------------------------------------
---------------------------------------------------------------------------------
*/

void IFunction::AddRef() {
  InterlockedIncrement(&refcnt);
}

void IFunction::Release() {
  if (InterlockedDecrement(&refcnt) <= 0)
    delete this;
}

#ifdef AVS_WINDOWS // translate to Linux error handling
// Translates a Windows error code to a human-readable text message.
static std::string GetLastErrorText(DWORD nErrorCode)
{
  wchar_t* msg;
  // Ask Windows to prepare a standard message for a GetLastError() code:
  if (0 == FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, NULL, nErrorCode, 0, (LPWSTR)&msg, 0, NULL))
    return("Unknown error");
  else
  {
    auto msg_utf8 = WideCharToUtf8(msg);
    std::string ret(msg_utf8.get());
    LocalFree(msg);
    return ret;
  }
}

// utf8 output
static bool GetRegString(HKEY rootKey, const char path[], const char entry[], std::string* result_utf8) {
  HKEY AvisynthKey;

  // Convert input path/entry (UTF-8/ANSI) to wide char for Unicode registry API
  auto path_w = Utf8ToWideChar(path);
  auto entry_w = Utf8ToWideChar(entry);

  if (RegOpenKeyExW(rootKey, path_w.get(), 0, KEY_READ, &AvisynthKey) != ERROR_SUCCESS)
    return false;

  DWORD type = 0;
  DWORD sizeBytes = 0;
  LONG rc = RegQueryValueExW(AvisynthKey, entry_w.get(), NULL, &type, NULL, &sizeBytes);
  if (rc != ERROR_SUCCESS) {
    RegCloseKey(AvisynthKey);
    return false;
  }

  // Handle empty value
  if (sizeBytes == 0) {
    *result_utf8 = std::string();
    RegCloseKey(AvisynthKey);
    return true;
  }

  // If value is stored as wide string, read via wide API and convert to UTF-8
  if (type == REG_SZ || type == REG_EXPAND_SZ) {
    // sizeBytes is number of bytes; number of wchar_t elements:
    size_t wcharCount = (sizeBytes / sizeof(wchar_t));
    // Ensure space for a terminating wchar_t
    std::vector<wchar_t> buf(wcharCount + 1);
    // Initialize to zero for safety
    buf.assign(wcharCount + 1, L'\0');

    rc = RegQueryValueExW(AvisynthKey, entry_w.get(), NULL, &type,
      reinterpret_cast<LPBYTE>(buf.data()), &sizeBytes);
    if (rc != ERROR_SUCCESS) {
      RegCloseKey(AvisynthKey);
      return false;
    }

    // Ensure null-termination (sizeBytes may include or exclude terminator)
    size_t charsRead = (sizeBytes / sizeof(wchar_t));
    if (charsRead == 0)
      buf[0] = L'\0';
    else
      buf[std::min(charsRead, buf.size() - 1)] = L'\0';

    auto utf8 = WideCharToUtf8(buf.data());
    *result_utf8 = std::string(utf8.get());

    RegCloseKey(AvisynthKey);
    return true;
  }

  // Fallback: read ANSI data and convert to UTF-8
  {
    DWORD sizeA = 0;
    rc = RegQueryValueExA(AvisynthKey, entry, NULL, NULL, NULL, &sizeA);
    if (rc != ERROR_SUCCESS) {
      RegCloseKey(AvisynthKey);
      return false;
    }

    std::vector<char> bufA(sizeA + 1);
    if (sizeA > 0)
      memset(bufA.data(), 0, sizeA + 1);

    rc = RegQueryValueExA(AvisynthKey, entry, NULL, NULL,
      reinterpret_cast<LPBYTE>(bufA.data()), &sizeA);
    if (rc != ERROR_SUCCESS) {
      RegCloseKey(AvisynthKey);
      return false;
    }

    // Ensure null-terminated
    bufA[std::min<size_t>(sizeA, bufA.size() - 1)] = '\0';

    // Convert ANSI -> wide (system codepage) -> UTF-8
    int wideLen = MultiByteToWideChar(CP_ACP, MB_PRECOMPOSED, bufA.data(), -1, NULL, 0);
    if (wideLen <= 0) {
      RegCloseKey(AvisynthKey);
      return false;
    }
    std::vector<wchar_t> wbuf(wideLen + 1);
    MultiByteToWideChar(CP_ACP, MB_PRECOMPOSED, bufA.data(), -1, wbuf.data(), wideLen);
    wbuf[wideLen] = L'\0';

    auto utf8 = WideCharToUtf8(wbuf.data());
    *result_utf8 = std::string(utf8.get());

    RegCloseKey(AvisynthKey);
    return true;
  }
}

#endif // AVS_WINDOWS

// see also: AVSFunction::TypeMatch
static bool IsParameterTypeSpecifier(char c) {
  switch (c) {
  case 'b': case 'i': case 'f': case 's': case 'c': case '.':
    // case 'd': case 'l':
    // from v11 f and i will accept 64 bit data as well
  case 'n':
  case 'a': // Arrays as function parameters
      return true;
    default:
      return false;
  }
}

static bool IsParameterTypeModifier(char c) {
  switch (c) {
    case '+': case '*':
      return true;
    default:
      return false;
  }
}

static bool IsValidParameterString(const char* p) {
  // does not check for logical errors such as
  // when unnamed untyped array (.+) is followed by additional parameters
  int state = 0;
  char c;
  while ((c = *p++) != '\0' && state != -1) {
    switch (state) {
      case 0:
        if (IsParameterTypeSpecifier(c)) {
          state = 1;
        }
        else if (c == '[') {
          state = 2;
        }
        else {
          state = -1;
        }
        break;

      case 1:
        if (IsParameterTypeSpecifier(c)) {
          // do nothing; stay in the current state
        }
        else if (c == '[') {
          state = 2;
        }
        else if (IsParameterTypeModifier(c)) {
          state = 0;
        }
        else {
          state = -1;
        }
        break;

      case 2:
        if (c == ']') {
          state = 3;
        }
        else {
          // do nothing; stay in the current state
        }
        break;

      case 3:
        if (IsParameterTypeSpecifier(c)) {
          state = 1;
        }
        else {
          state = -1;
        }
        break;
    }
  }

  // states 0, 1 are the only ending states we accept
  return state == 0 || state == 1;
}

/*
---------------------------------------------------------------------------------
---------------------------------------------------------------------------------
                                 AVSFunction
---------------------------------------------------------------------------------
---------------------------------------------------------------------------------
*/

static std::unique_ptr<char[]> DuplicateString(const char* source)
{
  if (!source)
    return {};

  const size_t length = std::strlen(source);
  auto result = std::make_unique<char[]>(length + 1);
  std::memcpy(result.get(), source, length + 1);
  return result;
}

AVSFunction::AVSFunction(void*) :
    AVSFunction(NULL, NULL, NULL, NULL, NULL, NULL, false, false)
{}

AVSFunction::AVSFunction(const char* _name, const char* _plugin_basename, const char* _param_types, apply_func_t _apply) :
    AVSFunction(_name, _plugin_basename, _param_types, _apply, NULL, NULL, false, false)
{}

AVSFunction::AVSFunction(const char* _name, const char* _plugin_basename, const char* _param_types, apply_func_t _apply, void *_user_data) :
    AVSFunction(_name, _plugin_basename, _param_types, _apply, _user_data, NULL, false, false)
{}

AVSFunction::AVSFunction(const char* _name, const char* _plugin_basename, const char* _param_types, apply_func_t _apply, void *_user_data, const char* _dll_path, 
  bool _isPluginAvs25, bool _isPluginPreV11C) :
    Function()
{
  std::string canonical_name;
  if (_name) {
    canonical_name.assign(_plugin_basename ? _plugin_basename : "");
    canonical_name.append("_").append(_name);
  }

  auto dll_path_owner = DuplicateString(_dll_path);
  auto name_owner = DuplicateString(_name);
  auto param_types_owner = DuplicateString(_param_types);
  auto canon_name_owner = DuplicateString(_name ? canonical_name.c_str() : nullptr);

  apply = _apply;
  user_data = _user_data;
  isPluginAvs25 = _isPluginAvs25;
  isPluginPreV11C = _isPluginPreV11C;

  dll_path = dll_path_owner.release();
  name = name_owner.release();
  param_types = param_types_owner.release();
  canon_name = canon_name_owner.release();
}

AVSFunction::~AVSFunction()
{
    delete [] canon_name;
    delete [] name;
    delete [] param_types;
    delete [] dll_path;
}

bool AVSFunction::empty() const
{
    return NULL == name;
}

bool AVSFunction::IsScriptFunction(const Function* func)
{
  return ( (func->apply == &(FunctionInstance::Execute_))
          || (func->apply == &(ScriptFunction::Execute))
          || (func->apply == &Eval)
          || (func->apply == &EvalOop)
          || (func->apply == &Import)
        );
}

bool AVSFunction::SingleTypeMatch(char type, const AVSValue& arg, bool strict) {
  switch (type) {
    case '.': return true;
    case 'b': return arg.IsBool();
    case 'i': return arg.IsInt(); // IsInt is true for long (int64) parameters as well, worst case they will be AsInt-ed, or can use AsLong
    case 'f': return arg.IsFloat() && (!strict || !arg.IsInt()); // IsFloat is true for 'double' as well
    case 's': return arg.IsString();
    case 'c': return arg.IsClip();
    case 'n': return arg.IsFunction();
    case 'a': return arg.IsArray(); // PF 161028 AVS+ script arrays
    default:  return false;
  }
}

bool AVSFunction::SingleTypeMatchArray(char type, const AVSValue& arg, bool strict) {
  if (!arg.IsArray())
    return false;

  for (int i = 0; i < arg.ArraySize(); i++)
  {
    if (!SingleTypeMatch(type, arg[i], strict))
      return false;
  }

  return true;
}


bool AVSFunction::TypeMatch(const char* param_types, const AVSValue* args, size_t num_args, bool strict, IScriptEnvironment* env) {

  bool optional = false;

  /* examples
  { "StackHorizontal", BUILTIN_FUNC_PREFIX, "cc+", StackHorizontal::Create },
  { "Spline", BUILTIN_FUNC_PREFIX, "[x]ff+[cubic]b", Spline },
  { "Select",   BUILTIN_FUNC_PREFIX, "i.+", Select },
  { "Array", BUILTIN_FUNC_PREFIX, ".*", ArrayCreate },
  { "IsArray",   BUILTIN_FUNC_PREFIX, ".", IsArray },
  { "ArrayGet",  BUILTIN_FUNC_PREFIX, ".s", ArrayGet },
  { "ArrayGet",  BUILTIN_FUNC_PREFIX, ".i+", ArrayGet }, // .+i+ syntax is not possible.
  { "ArraySize", BUILTIN_FUNC_PREFIX, ".", ArraySize },
  */

  // arguments are provided in a flattened way (flattened=array elements extracted)
  // e.g.    string array is provided here string,string,string

  // '*' or '+' to indicate "zero or more" or "one or more"
  // '.' matches a single argument of any type. To match multiple arguments of any type, use ".*" or ".+".

  size_t i = 0;
  while (i < num_args) {

    if (*param_types == '\0') {
      // more args than params
      return false;
    }

    if (*param_types == '[') {
      // named arg: skip over the name
      param_types = strchr(param_types+1, ']');
      if (param_types == NULL) {
        env->ThrowError("TypeMatch: unterminated parameter name (bug in filter)");
      }

      ++param_types;
      optional = true;

      if (*param_types == '\0') {
        env->ThrowError("TypeMatch: no type specified for optional parameter (bug in filter)");
      }
    }

    if (param_types[1] == '*') {
      // skip over initial test of type for '*' (since zero matches is ok)
      ++param_types;
    }

    // see also: IsParameterTypeSpecifier
    switch (*param_types) {
      case 'b': case 'i': case 'f': case 's': case 'c':
      // case 'd': case 'l':
      // from v11 f and i will accept 64 bit data as well
      case 'n':
      case 'a':
        // PF 2016: 'a' is special letter for script arrays, but if possible we are using .* and .+ (legacy Avisynth style) instead
        // Note (2021): 'a' is still not used
        // cons: no z or nz (+ or *) possibility
        //       no type check (array of int)
        //       cannot be used in plugins which are intended to work for Avisynth 2.6 Classic. ("a" is invalid in function signature -> plugin load error)
        // pros: clean syntax, accept _only_ arrays when required, no comma-delimited-list-to-array option (like in old Avisynth syntax)
        // array arguments are not necessarily "flattened" when TypeMatch is called.
        if (param_types[1] == '+' // parameter indicates an array-type args[i]
          && args[i].IsArray() // allow single e.g. 'c' parameter in place of a 'c+' requirement
          && *param_types != 'a'
          )
        {
          ++param_types; // will be found in case '+' section
          break;
        }

        if (   (!optional || args[i].Defined())
            && !SingleTypeMatch(*param_types, args[i], strict))
          return false;

        ++param_types;
        ++i;
        break;

      case '.': // any type
        // This allows even an array in the place of a "."
        // Use cases: IsArray "." can be fed with any AvsValue. ArrayGet ".i+" requires an array in the place of "." as well.
        // Array-ness of such AVSValue parameters can be checked in the function itself.
        ++param_types;
        ++i;
        break;
      case '+': case '*':
        // check array content type if required
        if (args[i].IsArray() && param_types[-1] != '.') {
          // A script can provide an array argument in an direct array-type variable.
          // e.g. a user defined script function function Summa(int_array "x") will translate to "[x]i*"
          // parameter list. Passing an integer array directly e.g. [1,2,3] will be handled here.
          // All elements in the array should match with the type character preceding '+' or '*'
          // (There was another option in legacy AviSynth: the comma separated values e.g. 1,2,3
          // could be recognized and moved to an unnamed array, this is check later)
          if (!SingleTypeMatchArray(param_types[-1], args[i], strict))
            return false;
          ++param_types;
          ++i;
        }
        else
        // Legacy Avisynth array check.
        // Array of arguments of known types last until an argument of another type is found.
        // This is the reason why an .+ or .* (array of anything) must only appear at the end
        // of the parameter list since we cannot detect type-change in an any-type argument sequence.
        if (!SingleTypeMatch(param_types[-1], args[i], strict)) {
          // we're done with the + or *, parameter type has been changed
          ++param_types;
        }
        else {
          // parameter type matched, step parameter pointer but leave type pointer
          ++i;
        }
        break;
      default:
        env->ThrowError("TypeMatch: invalid character in parameter list (bug in filter)");
    }
  }

  // We're out of args.  We have a match if one of the following is true:
  // (a) we're out of params.
  // (b) remaining params are named i.e. optional.
  // (c) we're at a '+' or '*' and any remaining params are optional.

  if (*param_types == '+'  || *param_types == '*')
    param_types += 1;

  if (*param_types == '\0' || *param_types == '[')
    return true;

  while (param_types[1] == '*') {
    param_types += 2;
    if (*param_types == '\0' || *param_types == '[')
      return true;
  }

  return false;
}

bool AVSFunction::ArgNameMatch(const char* param_types, size_t args_names_count, const char* const* arg_names) {

  for (size_t i=0; i<args_names_count; ++i) {
    if (arg_names[i]) {
      bool found = false;
      size_t len = strlen(arg_names[i]);
      for (const char* p = param_types; *p; ++p) {
        if (*p == '[') {
          p += 1;
          const char* q = strchr(p, ']');
          if (!q) return false;
          if (len == q-p && !_strnicmp(arg_names[i], p, q-p)) {
            found = true;
            break;
          }
          p = q+1;
        }
      }
      if (!found) return false;
    }
  }
  return true;
}

/*
---------------------------------------------------------------------------------
---------------------------------------------------------------------------------
                                 PluginFile
---------------------------------------------------------------------------------
---------------------------------------------------------------------------------
*/


struct PluginFile
{
  std::string FilePath;             // Fully qualified, canonical file path
  std::string BaseName;             // Only file name, without extension
  HMODULE Library;                  // LoadLibrary handle
  bool isPluginAvs25;
  bool isPluginPreV11C;
  bool isPluginC; // we register it, but it won't be used

  PluginFile(const std::string &filePath);
};

PluginFile::PluginFile(const std::string &filePath) :
  FilePath(GetFullPathNameWrapUtf8(filePath)), BaseName(), Library(NULL),
  isPluginAvs25(false), isPluginPreV11C(false), isPluginC(false)
{
  // Turn all '\' into '/'
  replace(FilePath, '\\', '/');

  // Find position of dot in extension
  size_t dot_pos = FilePath.rfind('.');

  // Find position of last directory slash
  size_t slash_pos = FilePath.rfind('/');

  // Extract basename
  if ((dot_pos != std::string::npos) && (slash_pos != std::string::npos))
  {// we have both a slash and a dot
    if (dot_pos > slash_pos)
      BaseName = FilePath.substr(slash_pos+1, dot_pos - slash_pos - 1);
    else
      BaseName = FilePath.substr(slash_pos+1, std::string::npos);
  }
  else if ((dot_pos == std::string::npos) && (slash_pos != std::string::npos))
  {// we have a slash but no dot
    // Extract basename
    BaseName = FilePath.substr(slash_pos+1, std::string::npos);
  }
  else
  {// everything else
    // Because we have used GetFullPathName, FilePath should contain an absolute path,
    // meaning that this case should be unreachable, but the devil never sleeps.
    assert(0);
    BaseName = FilePath;
  }
}

/*
---------------------------------------------------------------------------------
---------------------------------------------------------------------------------
                                 PluginManager
---------------------------------------------------------------------------------
---------------------------------------------------------------------------------
*/

PluginManager::PluginManager(InternalEnvironment* env) :
  Env(env), PluginInLoad(NULL), AutoloadExecuted(false), Autoloading(false), ExportBatch(false)
{
  env->SetGlobalVar("$PluginFunctions$", AVSValue(""));
}

void PluginManager::ClearAutoloadDirs()
{
  if (AutoloadExecuted)
    Env->ThrowError("Cannot modify directory list after the autoload procedure has already executed.");

  AutoloadDirs.clear();
}

static fs::path PathFromUtf8(const std::string& utf8)
{
#ifdef AVS_WINDOWS
  if (utf8.empty()) return fs::path();
  auto wstr = Utf8ToWideChar(utf8.c_str());
  return fs::path(wstr.get());
#else
  return fs::path(utf8);
#endif
}

void PluginManager::AddAutoloadDir(const std::string &dirPath_utf8, bool toFront)
{
  if (AutoloadExecuted)
    Env->ThrowError("Cannot modify directory list after the autoload procedure has already executed.");

  std::string dir(dirPath_utf8);

#if !defined(AVS_BSD)
// Any use of /proc should be avoided on BSD, since
// most of them have removed it or discourage its use.
// Thankfully, it actually looks like the need for it
// is to simply populate the PROGRAMDIR variable for
// AddAutoloadDirs, but on POSIX systems this variable
// should probably not be expected to be as flexible
// as it is on Windows, negating the need for pulling
// it out programmatically.  Since the macOS and Linux
// forms of the code still function, leave those alone.
std::string ExeFilePath;
#ifdef AVS_WINDOWS
  // get folder of our executable as wide char and convert to UTF-8
  {
    // A full buffer means the path may be cut (and on XP it is not zero terminated): retry with a larger one.
    std::vector<wchar_t> ExeFilePathW(AVS_MAX_PATH);
    DWORD len;
    while ((len = GetModuleFileNameW(NULL, ExeFilePathW.data(), (DWORD)ExeFilePathW.size())) >= ExeFilePathW.size()
      && ExeFilePathW.size() < 32768 * 2)
      ExeFilePathW.assign(ExeFilePathW.size() * 2, L'\0');
    if (len == 0 || len >= ExeFilePathW.size()) {
      // Fallback to empty string on failure
      ExeFilePath.clear();
    }
    else {
      ExeFilePathW[len] = L'\0';
      // Convert wide-char path to UTF-8 for internal use
      auto exe_utf8 = WideCharToUtf8(ExeFilePathW.data());
      ExeFilePath = exe_utf8.get();
    }
  }
#elif defined(AVS_HAIKU)
  {
    // Haiku API (libroot, linked by default): find_path with B_APP_IMAGE_SYMBOL refers to the program image,
    // B_FIND_PATH_IMAGE_PATH returns the path of its file. B_BUFFER_OVERFLOW if it does not fit.
    char buf[PATH_MAX + 1] {};
    if (find_path(B_APP_IMAGE_SYMBOL, B_FIND_PATH_IMAGE_PATH, NULL, buf, sizeof(buf)) == B_OK)
      ExeFilePath = buf;
  }
#else // AVS_POSIX
  char buf[PATH_MAX + 1] {};
#ifdef AVS_LINUX
  if (readlink("/proc/self/exe", buf, sizeof(buf) - 1) != -1)
#elif defined(AVS_MACOS)
  uint32_t size = sizeof(buf) - 1;
  if (_NSGetExecutablePath(buf, &size) == 0)
#endif // AVS_LINUX
  {
    ExeFilePath = buf;
  }
#endif
  std::string ExeFileDir(ExeFilePath);
  replace(ExeFileDir, '\\', '/');
  // Earlier this cut was skipped on Haiku, with this comment:
  //   "Haiku's exe path stuff differs enough from the *nix OSes
  //    that it fails spectacularly when loading the library in a client
  //    like avs2yuv or FFmpeg.  Try to skip this for now and hope
  //    this doesn't cause more errors."
  // Likely cause: Haiku had no path code, the path stayed empty, and erase(rfind('/')) = erase(npos) throws
  // std::out_of_range. Now Haiku gets the path from find_path, and without a '/' (e.g. the path could not be read)
  // PROGRAMDIR is empty on any system instead of the exception.
  const size_t last_slash = ExeFileDir.rfind('/');
  if (last_slash != std::string::npos)
    ExeFileDir.erase(last_slash);
  else
    ExeFileDir.clear();
#endif // !AVS_BSD

  // variable expansion
  // now "dir" is utf8, so we can use utf8 variants of macros
  replace_beginning(dir, "SCRIPTDIR", Env->GetVarString("$ScriptDirUtf8$", ""));
  replace_beginning(dir, "MAINSCRIPTDIR", Env->GetVarString("$MainScriptDirUtf8$", ""));
#if !defined(AVS_BSD)
  replace_beginning(dir, "PROGRAMDIR", ExeFileDir);
#endif

  // further macro expansions on Windows
  std::string plugin_dir;
#ifdef AVS_WINDOWS
  // folders are read as utf8, can contain non-ansi characters as well
  // where registry entry does not exist, delete the whole macro string if it contains only that macro
  #if defined (AVS_WINDOWS_X86)
    #if defined (__GNUC__)
      if (GetRegString(HKEY_CURRENT_USER, RegAvisynthKey, RegPluginDirPlus_GCC, &plugin_dir))
        replace_beginning(dir, "USER_PLUS_PLUGINS", plugin_dir);
      else
        replace_beginning(dir, "USER_PLUS_PLUGINS", "");
      if (GetRegString(HKEY_LOCAL_MACHINE, RegAvisynthKey, RegPluginDirPlus_GCC, &plugin_dir))
        replace_beginning(dir, "MACHINE_PLUS_PLUGINS", plugin_dir);
      else
        replace_beginning(dir, "MACHINE_PLUS_PLUGINS", "");
      // GCC builds have no classic plugin folder
      replace_beginning(dir, "USER_CLASSIC_PLUGINS", "");
      replace_beginning(dir, "MACHINE_CLASSIC_PLUGINS", "");
    #else
      // note: if e.g HKCU/PluginDir+ does not exist, USER_PLUS_PLUGINS as a string remain in search path
      if (GetRegString(HKEY_CURRENT_USER, RegAvisynthKey, RegPluginDirPlus, &plugin_dir))
        replace_beginning(dir, "USER_PLUS_PLUGINS", plugin_dir);
      else
        replace_beginning(dir, "USER_PLUS_PLUGINS", "");
      if (GetRegString(HKEY_LOCAL_MACHINE, RegAvisynthKey, RegPluginDirPlus, &plugin_dir))
        replace_beginning(dir, "MACHINE_PLUS_PLUGINS", plugin_dir);
      else
        replace_beginning(dir, "MACHINE_PLUS_PLUGINS", "");
      if (GetRegString(HKEY_CURRENT_USER, RegAvisynthKey, RegPluginDirClassic, &plugin_dir))
        replace_beginning(dir, "USER_CLASSIC_PLUGINS", plugin_dir);
      else
        replace_beginning(dir, "USER_CLASSIC_PLUGINS", "");
      if (GetRegString(HKEY_LOCAL_MACHINE, RegAvisynthKey, RegPluginDirClassic, &plugin_dir))
        replace_beginning(dir, "MACHINE_CLASSIC_PLUGINS", plugin_dir);
      else
        replace_beginning(dir, "MACHINE_CLASSIC_PLUGINS", "");
    #endif // _GNUC_
  #else
    // Windows ARM, like aarch64
    if (GetRegString(HKEY_CURRENT_USER, RegAvisynthKey, RegPluginDirPlus, &plugin_dir))
      replace_beginning(dir, "USER_PLUS_PLUGINS", plugin_dir);
    else
      replace_beginning(dir, "USER_PLUS_PLUGINS", "");
    if (GetRegString(HKEY_LOCAL_MACHINE, RegAvisynthKey, RegPluginDirPlus, &plugin_dir))
      replace_beginning(dir, "MACHINE_PLUS_PLUGINS", plugin_dir);
    else
      replace_beginning(dir, "MACHINE_PLUS_PLUGINS", "");
    if (GetRegString(HKEY_CURRENT_USER, RegAvisynthKey, RegPluginDirClassic, &plugin_dir))
      replace_beginning(dir, "USER_CLASSIC_PLUGINS", plugin_dir);
    else
      replace_beginning(dir, "USER_CLASSIC_PLUGINS", "");
    if (GetRegString(HKEY_LOCAL_MACHINE, RegAvisynthKey, RegPluginDirClassic, &plugin_dir))
      replace_beginning(dir, "MACHINE_CLASSIC_PLUGINS", plugin_dir);
    else
      replace_beginning(dir, "MACHINE_CLASSIC_PLUGINS", "");
  #endif // AVS_WINDOWS_X86
#endif // AVS_WINDOWS

  // replace backslashes with forward slashes
  replace(dir, '\\', '/');

  // append terminating slash if needed
  if (dir.size() > 0 && dir[dir.size()-1] != '/')
    dir.append("/");

  // remove double slashes
  while(replace(dir, "//", "/"));

  if (dir.empty())
    return;
  const std::string full = GetFullPathNameWrapUtf8(dir);
  // A folder is listed once: e.g. LD_LIBRARY_PATH holding /usr/local/lib gives the system plugin folder again,
  // or HKCU and HKLM name the same folder. Added again at the end: ignored (the earlier place has priority);
  // to the front: moved there.
  auto existing = std::find_if(AutoloadDirs.begin(), AutoloadDirs.end(), [&full](const std::string& d) {
#ifdef AVS_WINDOWS
    return streqi(d.c_str(), full.c_str());
#else
    return d == full;
#endif
  });
  if (existing != AutoloadDirs.end()) {
    if (!toFront)
      return;
    AutoloadDirs.erase(existing);
  }
  if (toFront)
    AutoloadDirs.insert(AutoloadDirs.begin(), full);
  else
    AutoloadDirs.push_back(full);
}

void PluginManager::AutoloadPlugins()
{
  if (AutoloadExecuted)
    return;

  AutoloadExecuted = true;

  // Make Autoloading (the variable) is reset also when a plugin or an .avsi throws,
  // otherwise later LoadPlugin calls and functions would be treated as autoloaded ones.
  struct AutoloadingGuard {
    bool& flag;
    AutoloadingGuard(bool& f) : flag(f) { flag = true; }
    ~AutoloadingGuard() { flag = false; }
  } autoloading_guard(Autoloading);
  // While the autoload runs, the names of the plugin functions are collected and published once at the end
  // (see FlushPendingExports). On an exception the names collected so far are still published.
  struct ExportBatchGuard {
    PluginManager& pm;
    bool published;
    ExportBatchGuard(PluginManager& p) : pm(p), published(false) { pm.ExportBatch = true; }
    ~ExportBatchGuard() {
      pm.ExportBatch = false;
      if (!published) {
        try { pm.FlushPendingExports(); } catch (...) {}
      }
    }
  } export_batch_guard(*this);


  // Load binary plugins
  // AutoLoadDirs are utf8 on Windows as well
  for (const std::string& dir : AutoloadDirs)
  {
    std::error_code ec;

#ifdef AVS_POSIX
#ifdef AVS_MACOS
    const char* binaryFilter = ".dylib";
#else
    const char* binaryFilter = ".so";
#endif
#else
    const char* binaryFilter = ".dll";
#endif

    // Build platform-native path from UTF-8 directory string
    fs::path dir_path = PathFromUtf8(dir);
    if (dir_path.empty())
      continue;

    for (auto& file : fs::directory_iterator(dir_path, fs::directory_options::skip_permission_denied | fs::directory_options::follow_directory_symlink, ec))
    {
#ifdef AVS_POSIX
      const bool extensionsMatch =
        file.path().extension() == binaryFilter; // case sensitive
#else
      auto ext_w = file.path().extension().wstring();
      auto ext_utf8 = WideCharToUtf8(ext_w.c_str());
      const bool extensionsMatch =
        streqi(ext_utf8.get(), binaryFilter);
#endif

      if (extensionsMatch)
      {
        // Convert filename back to UTF-8 for internal handling (plugin expects UTF-8 strings)
#ifdef AVS_POSIX
        std::string filename_utf8 = file.path().filename().generic_string();
#else
        auto fn_w = file.path().filename().wstring();
        auto fn_utf8 = WideCharToUtf8(fn_w.c_str());
        std::string filename_utf8 = fn_utf8.get();
#endif

        PluginFile p(concat(dir, filename_utf8)); // utf8 handled

        // Search for loaded plugins with the same base name.
        bool same_found = false;
        for (size_t i = 0; i < AutoLoadedPlugins.size(); ++i)
        {
#ifdef AVS_POSIX
          if (AutoLoadedPlugins[i].BaseName == p.BaseName) // case insentitive
#else
          if (streqi(AutoLoadedPlugins[i].BaseName.c_str(), p.BaseName.c_str()))
#endif
          {
            // Prevent loading a plugin with a basename that is
            // already loaded (from another autoload folder).
            same_found = true;
            break;
          }
        }

        if (same_found)
          continue;

        // Try to load plugin
        AVSValue dummy;
        LoadPlugin(p, false, &dummy);
      }
    }

    const char* scriptFilter = ".avsi";
    // Build platform-native path again (already available as dir_path)
    for (auto& file : fs::directory_iterator(dir_path, fs::directory_options::skip_permission_denied | fs::directory_options::follow_directory_symlink, ec)) // and not recursive_directory_iterator
    {
      const bool extensionsMatch =
#ifdef AVS_POSIX
        file.path().extension() == scriptFilter; // case sensitive
#else
        // Convert extension to UTF-8 for comparison
        ([](const fs::path &p, const char *filter)->bool {
          auto ext_w = p.extension().wstring();
          auto ext_utf8 = WideCharToUtf8(ext_w.c_str());
          return streqi(ext_utf8.get(), filter);
        })(file.path(), scriptFilter);
#endif

      if (extensionsMatch)
      {
        // CWDChanger expects a char*; we keep passing the UTF-8 dir here (as before).
        CWDChanger cwdchange(dir.c_str());

#ifdef AVS_POSIX
        std::string filename_utf8 = file.path().filename().generic_string();
#else
        auto fn_w = file.path().filename().wstring();
        auto fn_utf8 = WideCharToUtf8(fn_w.c_str());
        std::string filename_utf8 = fn_utf8.get();
#endif

        PluginFile p(concat(dir, filename_utf8));

        // Search for loaded avsi scripts with the same base name.
        bool same_found = false;
        for (size_t i = 0; i < AutoLoadedImports.size(); ++i)
        {
#ifdef AVS_POSIX
          if (AutoLoadedImports[i].BaseName == p.BaseName) // case insensitive
#else
          if (streqi(AutoLoadedImports[i].BaseName.c_str(), p.BaseName.c_str()))
#endif
          {
            // Prevent loading an avsi script with a basename that is
            // already loaded (from another autoload folder).
            same_found = true;
            break;
          }
        }

        if (same_found)
          continue;

        // Try to load script
        // At this point p.FilePath is always UTF-8
        AVSValue import_args[2] = { p.FilePath.c_str(), true };
        Env->Invoke("Import", AVSValue(import_args, 2));
        AutoLoadedImports.push_back(p);
      }
    }
  }
  FlushPendingExports();
  export_batch_guard.published = true;
}

PluginManager::~PluginManager()
{
  // Delete all AVSFunction objects that we created
  std::unordered_set<const AVSFunction*> function_set;
  for (const auto& lists : ExternalFunctions)
  {
      const FunctionList& funcList = lists.second;
      for (const auto& func : funcList)
        function_set.insert(func);
  }
  for (const auto& lists : AutoloadedFunctions)
  {
      const FunctionList& funcList = lists.second;
      for (const auto& func : funcList)
        function_set.insert(func);
  }
  for (const auto& func : function_set)
  {
      delete func;
  }


  // Unload plugin binaries
  for (size_t i = 0; i < LoadedPlugins.size(); ++i)
  {
    assert(LoadedPlugins[i].Library);
    FreeLibrary(LoadedPlugins[i].Library);
    LoadedPlugins[i].Library = NULL;
  }
  for (size_t i = 0; i < AutoLoadedPlugins.size(); ++i)
  {
    assert(AutoLoadedPlugins[i].Library);
    FreeLibrary(AutoLoadedPlugins[i].Library);
    AutoLoadedPlugins[i].Library = NULL;
  }

  Env = NULL;
  PluginInLoad = NULL;
}

// Publishes the names collected during AutoloadPlugins into $PluginFunctions$ with one SaveString.
// (Per registration, the list was re-saved; with n names that stores ~n^2/2 characters.)
// Also publishes the collected $Plugin!<name>!Params$ lists, one SaveString each.
void PluginManager::FlushPendingExports()
{
  if (!PendingFunctionList.empty()) {
    const char *oldFnList = Env->GetVarString("$PluginFunctions$", "");
    std::string FnList(oldFnList);
    if (!FnList.empty())
      FnList.push_back(' ');
    FnList.append(PendingFunctionList);
    PendingFunctionList.clear();
    Env->SetGlobalVar("$PluginFunctions$", AVSValue( Env->SaveString(FnList.c_str(), (int)FnList.size()) ));
  }
  if (!PendingParams.empty()) {
    auto pending = std::move(PendingParams);
    PendingParams.clear();
    for (const auto& p : pending)
      PublishParams(p.second.name.c_str(), p.second.list);
  }
}

void PluginManager::UpdateFunctionExports(const char* funcName, const char* funcParams, const char *exportVar)
{
  if (exportVar == NULL)
    exportVar = "$PluginFunctions$";

  // Update $PluginFunctions$: a space separated list, read by tools in pairs (AvsPMod: short name, then
  // "<dll>_<short name>") or one token per name (AVSMeter). Every entry must stay one token, so whitespace in a
  // name is replaced by '_'. The canonical name carries the DLL file name, which may contain spaces
  // (e.g. "TimeStretch 泳装 ű.dll"). The replaced name is only listed; it cannot be called from a script anyway.
  std::string listName(funcName);
  for (char& c : listName)
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
      c = '_';
  if (ExportBatch && strcmp(exportVar, "$PluginFunctions$") == 0) {
    // collected here, published by FlushPendingExports at the end of AutoloadPlugins
    if (!PendingFunctionList.empty())
      PendingFunctionList.push_back(' ');
    PendingFunctionList.append(listName);
  }
  else {
    const char *oldFnList = Env->GetVarString(exportVar, "");
    std::string FnList(oldFnList);
    if (FnList.size() > 0)    // if the list is not empty...
      FnList.push_back(' ');  // ...add a delimiting whitespace
    FnList.append(listName);
    Env->SetGlobalVar(exportVar, AVSValue( Env->SaveString(FnList.c_str(), (int)FnList.size()) ));
  }

  // Update $Plugin!...!Param$
  std::string param_id;
  param_id.reserve(128);
  param_id.append("$Plugin!");
  param_id.append(funcName);
  param_id.append("!Param$");
  Env->SetGlobalVar(Env->SaveString(param_id.c_str(), (int)param_id.size()), AVSValue(Env->SaveString(funcParams)));

  AppendParamsExport(funcName, funcParams);
}

// $Plugin!<name>!Params$: the parameter strings of every overload of <name>, one per line, in registration
// order ($Plugin!<name>!Param$ holds only the last one). A parameter string already listed is not added again
// (the same plugin loaded twice). An overload without parameters is an empty line.

// true if 'line' is one of the '\n' separated lines of 'list'
static bool ParamsListHasLine(const char* list, const char* line, size_t line_len)
{
  for (const char* p = list; ; ) {
    const char* end = strchr(p, '\n');
    const size_t len = end ? (size_t)(end - p) : strlen(p);
    if (len == line_len && strncmp(p, line, len) == 0)
      return true;
    if (end == nullptr)
      return false;
    p = end + 1;
  }
}

void PluginManager::AppendParamsExport(const char* funcName, const char* funcParams)
{
  if (ExportBatch) {
    // collected, published by FlushPendingExports: one SaveString per name instead of one per overload
    std::string key(funcName);
    for (char& c : key)
      if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a'); // variable names are ASCII case insensitive
    auto it = PendingParams.find(key);
    if (it == PendingParams.end())
      PendingParams.emplace(std::move(key), PendingParamsEntry{ funcName, funcParams });
    else if (!ParamsListHasLine(it->second.list.c_str(), funcParams, strlen(funcParams))) {
      it->second.list.push_back('\n');
      it->second.list.append(funcParams);
    }
    return;
  }
  PublishParams(funcName, funcParams);
}

// Adds the lines (one or more parameter strings, '\n' separated) not listed yet to $Plugin!<name>!Params$.
void PluginManager::PublishParams(const char* funcName, const std::string& lines)
{
  std::string params_id;
  params_id.reserve(128);
  params_id.append("$Plugin!");
  params_id.append(funcName);
  params_id.append("!Params$");

  const char* old = Env->GetVarString(params_id.c_str(), nullptr);
  std::string list;
  if (old == nullptr)
    list = lines;
  else {
    list = old;
    bool added = false;
    for (size_t pos = 0; ; ) {
      const size_t end = lines.find('\n', pos);
      const size_t len = (end == std::string::npos ? lines.size() : end) - pos;
      if (!ParamsListHasLine(old, lines.c_str() + pos, len)) {
        list.push_back('\n');
        list.append(lines, pos, len);
        added = true;
      }
      if (end == std::string::npos)
        break;
      pos = end + 1;
    }
    if (!added)
      return;
  }
  Env->SetGlobalVar(Env->SaveString(params_id.c_str(), (int)params_id.size()),
    AVSValue(Env->SaveString(list.c_str(), (int)list.size())));
}

bool PluginManager::LoadPlugin(const char* path, bool throwOnError, AVSValue *result)
{
  auto pf = PluginFile { path };
  return LoadPlugin(pf, throwOnError, result);
}
#ifdef AVS_WINDOWS
// Reads the machine type from the PE header. Wide path: imagehlp's MapAndLoad takes only an ANSI path.
static bool Is64BitDLL(const std::wstring& path_w, bool &bIs64BitDLL)
{
  bIs64BitDLL = false;
  HANDLE h = CreateFileW(path_w.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  if (h == INVALID_HANDLE_VALUE)
    return false;

  bool ok = false;
  IMAGE_DOS_HEADER dos;
  DWORD read = 0;
  if (ReadFile(h, &dos, sizeof(dos), &read, NULL) && read == sizeof(dos) &&
    dos.e_magic == IMAGE_DOS_SIGNATURE && dos.e_lfanew > 0)
  {
    LARGE_INTEGER pos;
    pos.QuadPart = dos.e_lfanew;
    DWORD signature = 0;
    IMAGE_FILE_HEADER file_header;
    if (SetFilePointerEx(h, pos, NULL, FILE_BEGIN) &&
      ReadFile(h, &signature, sizeof(signature), &read, NULL) && read == sizeof(signature) &&
      signature == IMAGE_NT_SIGNATURE &&
      ReadFile(h, &file_header, sizeof(file_header), &read, NULL) && read == sizeof(file_header))
    {
      bIs64BitDLL = file_header.Machine != IMAGE_FILE_MACHINE_I386; // 64 bit image
      ok = true;
    }
  }
  CloseHandle(h);
  return ok;
}
#endif //AVS_WINDOWS
bool PluginManager::LoadPlugin(PluginFile &plugin, bool throwOnError, AVSValue *result)
{
  std::vector<PluginFile>& PluginList = Autoloading ? AutoLoadedPlugins : LoadedPlugins;

  for (size_t i = 0; i < PluginList.size(); ++i)
  {
    if (streqi(PluginList[i].FilePath.c_str(), plugin.FilePath.c_str()))
    {
      // Imitate successful loading if the plugin is already loaded
      plugin = PluginList[i];
      return true;
    }
  }

  plugin.isPluginAvs25 = false;
  plugin.isPluginPreV11C = false;
  plugin.isPluginC = false;

#ifdef AVS_WINDOWS
  // FilePath is UTF-8: use the wide API, the ANSI one would read it in the ANSI code page.
  // LOAD_WITH_ALTERED_SEARCH_PATH needs backslashes.
  std::wstring path_w = Utf8ToWideChar(plugin.FilePath.c_str()).get();
  std::replace(path_w.begin(), path_w.end(), L'/', L'\\');

  // Search for dependent DLLs in the plugin's directory too
  std::wstring plugin_dir_w = path_w.substr(0, path_w.rfind(L'\\'));
  DllDirChanger dllchange(plugin_dir_w.c_str());

  // Load the dll into memory
  plugin.Library = LoadLibraryExW(path_w.c_str(), 0, LOAD_WITH_ALTERED_SEARCH_PATH);
  if (plugin.Library == NULL)
  {
    DWORD errCode = GetLastError();

    // Bitness mixing always throws an error, regardless of throwOnError state
    // By this new behaviour even plugin auto-load will fail
    bool bIs64BitDLL;
    bool succ = Is64BitDLL(path_w, bIs64BitDLL);
    if (succ) {
      const bool selfIs32 = sizeof(void *) == 4;
      if (selfIs32 && bIs64BitDLL)
        Env->ThrowError("Cannot load a 64 bit DLL in 32 bit Avisynth: '%s'.\n", plugin.FilePath.c_str());
      if (!selfIs32 && !bIs64BitDLL)
        Env->ThrowError("Cannot load a 32 bit DLL in 64 bit Avisynth: '%s'.\n", plugin.FilePath.c_str());
    }
    if (throwOnError)
    {
      Env->ThrowError("Cannot load file '%s'. Platform returned code %d:\n%s", plugin.FilePath.c_str(), errCode, GetLastErrorText(errCode).c_str());
    }
    else
      return false;
  }
#else // AVS_POSIX
  plugin.Library = dlopen(plugin.FilePath.c_str(), RTLD_LAZY);
  if (plugin.Library == NULL)
  {
    // e.g. a dependency library is missing: autoload skips it, like on Windows
    if (throwOnError)
      Env->ThrowError("Cannot load file '%s'. Reason: %s", plugin.FilePath.c_str(), dlerror());
    else
      return false;
  }
#endif

  // Try to load various plugin interfaces
  std::string avsexception26_message;
  const int avs26res = TryAsAvs26(plugin, result, avsexception26_message);
  if (avs26res != 0) // 0: OK, plugin had AvisynthPluginInit3Func
  {
    if (avs26res != 1) { // 1: AvisynthPluginInit3Func not found 
      // plugin entry point exists but exception was thrown
      // Bad plugin, we must report the exception immediately regardless of throwOnError
      // Message could be from plugin author or, e.g., from env->AddFunction()
      Env->ThrowError("'%s' plugin loading error:\n%s", plugin.FilePath.c_str(), avsexception26_message.c_str());
    }

    if (!TryAsAvsC(plugin, result)) // V11: try avisynth_c_plugin_init2, plugin is 64 bit capable
    {
      if (!TryAsAvsPreV11C(plugin, result))  // try avisynth_c_plugin_init, plugin is not 64 bit capable, 64 bit data will be casted down to int/float
      {
        if (!TryAsAvs25(plugin, result))
        {
          FreeLibrary(plugin.Library);
          plugin.Library = NULL;

          if (throwOnError)
            Env->ThrowError("'%s' cannot be used as a plugin for AviSynth.", plugin.FilePath.c_str());
          else
            return false;
        }
      }
    }
  }

  PluginList.push_back(plugin);
  return true;
}

std::string PluginManager::ListAutoloadDirs()
{
  // lf separated list, no separator after the last one
  std::string result;
  if (!AutoloadDirs.empty()) {
    result = AutoloadDirs[0];
    for (size_t i = 1; i < AutoloadDirs.size(); ++i) {
      result += "\n" + AutoloadDirs[i];
    }
  }
  return result;
}

// Names of the functions registered from autoloaded plugins, one per line, exactly as registered (spaces kept).
// Both the plain name and the canonical "<dll base name>_<name>" are listed (each is a key of the map).
// AutoloadedFunctions is a std::map, so the order is the case insensitive name order.
std::string PluginManager::ListAutoloadedFunctions()
{
  std::string result;
  for (const auto& entry : AutoloadedFunctions) {
    if (!result.empty())
      result += '\n';
    result += entry.first;
  }
  return result;
}

const AVSFunction* PluginManager::Lookup(const FunctionMap& map, const char* search_name, const AVSValue* args, size_t num_args,
                    bool strict, size_t args_names_count, const char* const* arg_names) const
{
    FunctionMap::const_iterator list_it = map.find(search_name);
    if (list_it == map.end())
      return NULL;

    for ( FunctionList::const_reverse_iterator func_it = list_it->second.rbegin();
          func_it != list_it->second.rend();
          ++func_it)
    {
      const AVSFunction *func = *func_it;
      if (AVSFunction::TypeMatch(func->param_types, args, num_args, strict, Env) &&
          AVSFunction::ArgNameMatch(func->param_types, args_names_count, arg_names)
         )
      {
        return func;
      }
    }

    return NULL;
}

const AVSFunction* PluginManager::Lookup(const char* search_name, const AVSValue* args, size_t num_args,
                    bool strict, size_t args_names_count, const char* const* arg_names) const
{
  /* Lookup in non-autoloaded functions first, so that they take priority */
  const AVSFunction* func = Lookup(ExternalFunctions, search_name, args, num_args, strict, args_names_count, arg_names);
  if (func != NULL)
    return func;

  /* If not found, look amongst the autoloaded */
  return Lookup(AutoloadedFunctions, search_name, args, num_args, strict, args_names_count, arg_names);
}

bool PluginManager::FunctionExists(const char* name) const
{
    bool autoloaded = (AutoloadedFunctions.find(name) != AutoloadedFunctions.end());
    return autoloaded || (ExternalFunctions.find(name) != ExternalFunctions.end());
}

// A minor helper function
static bool FunctionListHasDll(const FunctionList &list, const char *dll_path)
{
    for (const auto &f : list) {
        if ( (nullptr == f->dll_path) || (nullptr == dll_path) ) {
            if (f->dll_path == dll_path) {
                return true;
            }
        } else if (streqi(f->dll_path, dll_path)) {
            return true;
        }
    }
    return false;
}

void PluginManager::AddFunction(const char* name, const char* params, IScriptEnvironment::ApplyFunc apply, void* user_data, const char *exportVar,
  bool isCalledFromAvs25Interface,
  bool isCalledFromPreV11CInterface)
{
  if (!IsValidParameterString(params))
    Env->ThrowError("%s has an invalid parameter string (bug in filter)", name);

  FunctionMap& functions = Autoloading ? AutoloadedFunctions : ExternalFunctions;

  AVSFunction *newFunc = NULL;
  if (PluginInLoad != NULL)
  {
    // either called using IScriptEnvironment_Avs25 or we are inside of a CPPv2.5 plugin load
    const bool isAvs25like = isCalledFromAvs25Interface || PluginInLoad->isPluginAvs25;
    
    // During function instantiation the new V11 64 bit 'l'ong/'d'ouble
    // parameters must be converted to int/float instead.
    // If 64->32-bit conversion is not done, the pre-V11 C plugin does not detect 
    // AVS_Value type properly, since the type check is not performed through interface calls.
    // The 'baked code' in avisynth_c.h does not know about 'l'ong or 'd'ouble type: 
    // IsInt() / IsFloat() or avs_is_int() / avs_is_float() would return false on the new 64 bit types.

    // How Avisynth detects that a C plugin 'knows' about 64 bit types?
    // - the plugin is 64 bit aware plugin, works with regular IScriptEnvironment
    //   - When avisynth_c_plugin_init2 is available (PluginInLoad->isPluginC is set)
    //   - When C client called avs_create_script_environment(ver) with ver>=11.
    // - the plugin is pre-V11 C plugin and we pass IScriptEnvironment_AvsPreV11C
    //   - when the plugin responded only to avisynth_c_plugin_init;
    //     (PluginInLoad->isPluginPerV11C is true)
    //   - C client called avs_create_script_environment(ver) with ver<11
    //     (isCalledFromPreV11CInterface is true)

    const bool isPrev11Clike = isCalledFromPreV11CInterface || PluginInLoad->isPluginPreV11C;
    newFunc = new AVSFunction(name, PluginInLoad->BaseName.c_str(), params, apply, user_data, PluginInLoad->FilePath.c_str(),
      isAvs25like, isPrev11Clike);
  }
  else
  {
    // Not plugin load case.
    // AddFunction or avs_add_function was called by a client
    // (a C client which directly loads avisynth)
    // or when called from a cpp v2.5 level script environtment. 
    // isCalledFromAvs25Interface: IScriptEnvironment_Avs25->AddFunction
    newFunc = new AVSFunction(name, NULL, params, apply, user_data, NULL, 
      isCalledFromAvs25Interface, 
      isCalledFromPreV11CInterface
    );
  }

  // Warn user if a function with the same name is already registered by another plugin
  {
      const auto &it = functions.find(newFunc->name);
      if ( (functions.end() != it) && !FunctionListHasDll(it->second, newFunc->dll_path) )
      {
          OneTimeLogTicket ticket(LOGTICKET_W1008, newFunc->name);
          Env->LogMsgOnce(ticket, LOGLEVEL_WARNING, "%s() is defined by multiple plugins. Calls to this filter might be ambiguous and could result in the wrong function being called.", newFunc->name);
      }
  }

  functions[newFunc->name].push_back(newFunc);
  UpdateFunctionExports(newFunc->name, newFunc->param_types, exportVar);

  if (NULL != newFunc->canon_name)
  {
      // Warn user if a function with the same name is already registered by another plugin
      {
          const auto &it = functions.find(newFunc->canon_name);
          if ((functions.end() != it) && !FunctionListHasDll(it->second, newFunc->dll_path))
          {
              OneTimeLogTicket ticket(LOGTICKET_W1008, newFunc->canon_name);
              Env->LogMsgOnce(ticket, LOGLEVEL_WARNING, "%s() is defined by multiple plugins. Calls to this filter might be ambiguous and could result in the wrong function being called.", newFunc->name);
          }
      }

      functions[newFunc->canon_name].push_back(newFunc);
      UpdateFunctionExports(newFunc->canon_name, newFunc->param_types, exportVar);
  }
}

std::string PluginManager::PluginLoading() const
{
    if (NULL == PluginInLoad)
        return std::string();
    else
        return PluginInLoad->BaseName;
}

// 0: success
// 1: no AvisynthPluginInit3Func
// 2: Avisynth exception
// 3: other exception
int PluginManager::TryAsAvs26(PluginFile &plugin, AVSValue *result, std::string &avsexception_message)
{
#ifdef AVS_WINDOWS
  extern const AVS_Linkage* const AVS_linkage; // In interface.cpp
#else
  extern const AVS_Linkage* AVS_linkage; // In interface.cpp, not const on POSIX
#endif
#ifdef AVS_POSIX
  AvisynthPluginInit3Func AvisynthPluginInit3 = (AvisynthPluginInit3Func)dlsym(plugin.Library, "AvisynthPluginInit3");
#elif defined(GCC_WIN32)
  AvisynthPluginInit3Func AvisynthPluginInit3 = (AvisynthPluginInit3Func)GetProcAddress(plugin.Library, "_AvisynthPluginInit3");
  if (!AvisynthPluginInit3)
    AvisynthPluginInit3 = (AvisynthPluginInit3Func)GetProcAddress(plugin.Library, "AvisynthPluginInit3@8");
#else
  AvisynthPluginInit3Func AvisynthPluginInit3 = (AvisynthPluginInit3Func)GetProcAddress(plugin.Library, "AvisynthPluginInit3");
  if (!AvisynthPluginInit3)
    AvisynthPluginInit3 = (AvisynthPluginInit3Func)GetProcAddress(plugin.Library, "_AvisynthPluginInit3@8");
#endif

  int success = 0; // O.K.
  avsexception_message = "";
  if (AvisynthPluginInit3 == NULL)
    return 1; // not found
  else
  {
    PluginInLoad = &plugin;
    // a bad plugin can kill everything if it uses e.g. an old IScriptEnvironment2
    try {
      *result = AvisynthPluginInit3(Env, AVS_linkage);
    }
    catch (const AvisynthError& error) {
      avsexception_message = error.msg;
      success = 2;
    }
    catch (const std::exception& ex) {
      avsexception_message = ex.what();
      success = 3;
    }
    catch (...) {
      avsexception_message = "Unknown exception";
      success = 3;
    }
    PluginInLoad = NULL;
  }

  return success;
}

bool PluginManager::TryAsAvs25(PluginFile &plugin, AVSValue *result)
{
#ifdef AVS_POSIX
  AvisynthPluginInit2Func AvisynthPluginInit2 = (AvisynthPluginInit2Func)dlsym(plugin.Library, "AvisynthPluginInit2");
#elif defined(GCC_WIN32)
  AvisynthPluginInit2Func AvisynthPluginInit2 = (AvisynthPluginInit2Func)GetProcAddress(plugin.Library, "_AvisynthPluginInit2");
  if (!AvisynthPluginInit2)
    AvisynthPluginInit2 = (AvisynthPluginInit2Func)GetProcAddress(plugin.Library, "AvisynthPluginInit2@4");
#else
  AvisynthPluginInit2Func AvisynthPluginInit2 = (AvisynthPluginInit2Func)GetProcAddress(plugin.Library, "AvisynthPluginInit2");
  if (!AvisynthPluginInit2)
    AvisynthPluginInit2 = (AvisynthPluginInit2Func)GetProcAddress(plugin.Library, "_AvisynthPluginInit2@4");
#endif

  bool success = true;
  if (AvisynthPluginInit2 == NULL)
    return false;
  else
  {
    PluginInLoad = &plugin;
    // in case of a crash in init2
    try {
      // Pass the 2.5 variant IScriptEnvironment, which has different Invoke
      // and AddFunction method to avoid array copy/free problems.
      // (NEW_AVSVALUE compatibility: "baked code" strikes back)

      // set before AddFunction callbacks happen from the AvisynthPluginInit2 called below
      plugin.isPluginAvs25 = true;
      *result = AvisynthPluginInit2(Env->GetEnv25());
    }
    catch (...)
    {
      success = false;
    }
    PluginInLoad = NULL;
  }

  return success;
}

bool PluginManager::TryAsAvsPreV11C(PluginFile& plugin, AVSValue* result)
{
#ifdef AVS_POSIX
  AvisynthCPluginInitFunc AvisynthCPluginInit = (AvisynthCPluginInitFunc)dlsym(plugin.Library, "avisynth_c_plugin_init");
#else
#ifdef _WIN64
  AvisynthCPluginInitFunc AvisynthCPluginInit = (AvisynthCPluginInitFunc)GetProcAddress(plugin.Library, "avisynth_c_plugin_init");
  if (!AvisynthCPluginInit)
    AvisynthCPluginInit = (AvisynthCPluginInitFunc)GetProcAddress(plugin.Library, "_avisynth_c_plugin_init@4");
#else // _WIN32
  AvisynthCPluginInitFunc AvisynthCPluginInit = (AvisynthCPluginInitFunc)GetProcAddress(plugin.Library, "_avisynth_c_plugin_init@4");
  if (!AvisynthCPluginInit)
    AvisynthCPluginInit = (AvisynthCPluginInitFunc)GetProcAddress(plugin.Library, "avisynth_c_plugin_init@4");
  if (!AvisynthCPluginInit)
    AvisynthCPluginInit = (AvisynthCPluginInitFunc)GetProcAddress(plugin.Library, "avisynth_c_plugin_init");
#endif
#endif // AVS_POSIX

  if (AvisynthCPluginInit == NULL)
    return false;
  else
  {
    PluginInLoad = &plugin;
    // set before AddFunction callbacks happen from the AvisynthCPluginInit called below
    plugin.isPluginPreV11C = true; // no array deep copy/free when NEW_AVSVALUE
    {
      AVS_ScriptEnvironment e;
      // Only for a plugin with avisynth_c_plugin_init and no avisynth_c_plugin_init2 (TryAsAvsC
      // found no init2, it gets the full Env there). Pass the pre-V11 variant (like its functions
      // get it later): avs_invoke results inside init are converted to 32 bit as well, e.g. Pi()
      // is float, not double.
      // avs_add_function goes through AddFunctionPreV11C, marks the function the same way.
      e.env = reinterpret_cast<IScriptEnvironment*>(Env->GetEnvPreV11C());
      AVS_ScriptEnvironment* pe;
      pe = &e;
      const char* s = NULL;
#if defined(X86_32) && defined(MSVC)
      int callok = 1; // (stdcall)
      __asm // Tritical - Jan 2006
      {
        push eax
        push edx

        push 0x12345678		// Stash a known value

        mov eax, pe			// Env pointer
        push eax			// Arg1
        call AvisynthCPluginInit			// avisynth_c_plugin_init

        lea edx, s			// return value is in eax
        mov DWORD PTR[edx], eax

        pop eax				// Get top of stack
        cmp eax, 0x12345678	// Was it our known value?
        je end				// Yes! Stack was cleaned up, was a stdcall

        lea edx, callok
        mov BYTE PTR[edx], 0 // Set callok to 0 (_cdecl)

        pop eax				// Get 2nd top of stack
        cmp eax, 0x12345678	// Was this our known value?
        je end				// Yes! Stack is now correctly cleaned up, was a _cdecl

        mov BYTE PTR[edx], 2 // Set callok to 2 (bad stack)
        end:
        pop edx
          pop eax
      }
      switch (callok)
      {
      case 0:   // cdecl
#ifdef AVSC_USE_STDCALL
        Env->ThrowError("Avisynth 2 C Plugin '%s' has wrong calling convention! Must be _stdcall.", plugin.BaseName.c_str());
#endif
        break;
      case 1:   // stdcall
#ifndef AVSC_USE_STDCALL
        Env->ThrowError("Avisynth 2 C Plugin '%s' has wrong calling convention! Must be _cdecl.", plugin.BaseName.c_str());
#endif
        break;
      case 2:
        Env->ThrowError("Avisynth 2 C Plugin '%s' has corrupted the stack.", plugin.BaseName.c_str());
      }
#else
      s = AvisynthCPluginInit(pe);
#endif
      //  if (s == 0)
      //    Env->ThrowError("Avisynth 2 C Plugin '%s' returned a NULL pointer.", plugin.BaseName.c_str());

      *result = AVSValue(s);
    }
    PluginInLoad = NULL;
  }

  return true;
}


// v11 capable: C plugin implements avisynth_c_plugin_init2!
bool PluginManager::TryAsAvsC(PluginFile& plugin, AVSValue* result)
{
#ifdef AVS_POSIX
  AvisynthCPluginInitFunc AvisynthCPluginInit = (AvisynthCPluginInitFunc)dlsym(plugin.Library, "avisynth_c_plugin_init2");
#else
#ifdef _WIN64
  AvisynthCPluginInitFunc AvisynthCPluginInit = (AvisynthCPluginInitFunc)GetProcAddress(plugin.Library, "avisynth_c_plugin_init2");
  if (!AvisynthCPluginInit)
    AvisynthCPluginInit = (AvisynthCPluginInitFunc)GetProcAddress(plugin.Library, "_avisynth_c_plugin_init2@4");
#else // _WIN32
  AvisynthCPluginInitFunc AvisynthCPluginInit = (AvisynthCPluginInitFunc)GetProcAddress(plugin.Library, "_avisynth_c_plugin_init2@4");
  if (!AvisynthCPluginInit)
    AvisynthCPluginInit = (AvisynthCPluginInitFunc)GetProcAddress(plugin.Library, "avisynth_c_plugin_init2@4");
  if (!AvisynthCPluginInit)
    AvisynthCPluginInit = (AvisynthCPluginInitFunc)GetProcAddress(plugin.Library, "avisynth_c_plugin_init2");
#endif
#endif // AVS_POSIX

  if (AvisynthCPluginInit == NULL)
    return false;
  else
  {
    PluginInLoad = &plugin;
    // set before AddFunction callbacks happen from the AvisynthCPluginInit called below
    plugin.isPluginC = true; // no array deep copy/free when NEW_AVSVALUE, but 64 bit data capable
    {
      AVS_ScriptEnvironment e;
      e.env = Env;
      AVS_ScriptEnvironment* pe;
      pe = &e;
      const char* s = NULL;
#if defined(X86_32) && defined(MSVC)
      int callok = 1; // (stdcall)
      __asm // Tritical - Jan 2006
      {
        push eax
        push edx

        push 0x12345678		// Stash a known value

        mov eax, pe			// Env pointer
        push eax			// Arg1
        call AvisynthCPluginInit			// avisynth_c_plugin_init

        lea edx, s			// return value is in eax
        mov DWORD PTR[edx], eax

        pop eax				// Get top of stack
        cmp eax, 0x12345678	// Was it our known value?
        je end				// Yes! Stack was cleaned up, was a stdcall

        lea edx, callok
        mov BYTE PTR[edx], 0 // Set callok to 0 (_cdecl)

        pop eax				// Get 2nd top of stack
        cmp eax, 0x12345678	// Was this our known value?
        je end				// Yes! Stack is now correctly cleaned up, was a _cdecl

        mov BYTE PTR[edx], 2 // Set callok to 2 (bad stack)
        end:
        pop edx
          pop eax
      }
      switch (callok)
      {
      case 0:   // cdecl
#ifdef AVSC_USE_STDCALL
        Env->ThrowError("Avisynth C Plugin '%s' has wrong calling convention! Must be _stdcall.", plugin.BaseName.c_str());
#endif
        break;
      case 1:   // stdcall
#ifndef AVSC_USE_STDCALL
        Env->ThrowError("Avisynth C Plugin '%s' has wrong calling convention! Must be _cdecl.", plugin.BaseName.c_str());
#endif
        break;
      case 2:
        Env->ThrowError("Avisynth C Plugin '%s' has corrupted the stack.", plugin.BaseName.c_str());
      }
#else
      s = AvisynthCPluginInit(pe);
#endif

      * result = AVSValue(s);
    }
    PluginInLoad = NULL;
  }

  return true;
}

/*
---------------------------------------------------------------------------------
---------------------------------------------------------------------------------
                                 LoadPlugin
---------------------------------------------------------------------------------
---------------------------------------------------------------------------------
*/

AVSValue LoadPlugin(AVSValue args, void*, IScriptEnvironment* env)
{
  IScriptEnvironment2 *env2 = static_cast<IScriptEnvironment2*>(env);

  bool success = true;
  const bool utf8 = args[1].AsBool(false); // default: false (ANSI on Windows), n/a on other OS
  for (int i = 0; i < args[0].ArraySize(); ++i)
  {
    AVSValue dummy;
    auto path_utf8 = charToUtf8(args[0][i].AsString(), utf8);
    success &= env2->LoadPlugin(path_utf8.c_str(), true, &dummy); // accepts only utf8 paths on all OS
  }

  return AVSValue(success);
}

extern const AVSFunction Plugin_functions[] = {
  {"LoadPlugin", BUILTIN_FUNC_PREFIX, "s+[utf8]b", LoadPlugin},
  {"LoadCPlugin", BUILTIN_FUNC_PREFIX, "s+[utf8]b", LoadPlugin },          // for compatibility with older scripts
  {"Load_Stdcall_Plugin", BUILTIN_FUNC_PREFIX, "s+[utf8]b", LoadPlugin },  // for compatibility with older scripts
  { 0 }
};
