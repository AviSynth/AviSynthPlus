// Avisynth+ - Avisynth Neo interface (INeoEnv, PNeoEnv)
//
// Moved out of avisynth.h (3.7.7), core only, like CompatEnvironment.h (the AviSynth 2.5 and pre-V11 C
// interfaces). Not part of the plugin API: the interface is not frozen and there is no official build or test
// with it. The script environment still implements it, and avisynth.h keeps the GetNeoEnv slot of AVS_Linkage,
// so plugins built with PNeoEnv (the unofficial CUDA ones: GetDevice, GetDeviceStream, DeviceAddCallback,
// GetFrame on a device are only here) keep working. A developer who still needs it can copy this header and
// include it after avisynth.h.
//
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
// Linking Avisynth statically or dynamically with other modules is making
// a combined work based on Avisynth.  Thus, the terms and conditions of
// the GNU General Public License cover the whole combination.
//
// As a special exception, the copyright holders of Avisynth give you
// permission to link Avisynth with independent modules that communicate
// with Avisynth solely through the interfaces defined in avisynth.h,
// regardless of the license terms of these independent modules, and to
// copy and distribute the resulting combined work under terms of your
// choice, provided that every copy of the combined work is accompanied
// by a complete copy of the source code of Avisynth (the version of
// Avisynth used to produce the combined work), being distributed under
// the terms of the GNU General Public License plus this exception.  An
// independent module is a module which is not derived from or based on
// Avisynth, such as 3rd-party filters, import and export plugins, or
// graphical user interfaces.

#ifndef AVSCORE_NEOENVIRONMENT_H
#define AVSCORE_NEOENVIRONMENT_H

#include <avisynth.h>

// To allow Avisynth+ add functions to IScriptEnvironment2,
// Neo defines another new interface, INeoEnv.
// INeoEnv and the legacy interfaces (IScriptEnvironment/IScriptEnvironment2)
// share the same ScriptEnvironment instance. The function with the same signature
// is exactly identical and there is no limitation to switch interfaces.
// You can use any interface you like.
// Note to plugin authors : The interface is not stable, see comments in IScriptEnvironment2

// The order of functions are arbitrary, no need to keep the VMT table compatibility and match 
// with the strict IScriptEnvironment order.
class INeoEnv {
public:
  virtual ~INeoEnv() {}

  typedef IScriptEnvironment::NotFound NotFound;
  typedef IScriptEnvironment::ApplyFunc ApplyFunc;
  typedef IScriptEnvironment::ShutdownFunc ShutdownFunc;

  virtual void __stdcall DeleteScriptEnvironment() = 0;

  virtual const AVS_Linkage* __stdcall GetAVSLinkage() = 0;

  // Get legacy interface (Avisynth+)
  virtual IScriptEnvironment2* __stdcall GetEnv2() = 0;
  // Get compatibility interface for AVS CPP 2.5 plugins
  virtual IScriptEnvironment_Avs25* __stdcall GetEnv25() = 0;
  // Get compatibility interface for older AVS C plugins
  virtual IScriptEnvironment_AvsPreV11C* __stdcall GetEnvPreV11C() = 0;

  // Generic system to ask for various properties
  virtual size_t  __stdcall GetEnvProperty(AvsEnvProperty prop) = 0;
  virtual int __stdcall GetCPUFlags() = 0;

  // Plugin functions
  virtual bool __stdcall LoadPlugin(const char* filePath, bool throwOnError, AVSValue *result) = 0;
  virtual void __stdcall AddAutoloadDir(const char* dirPath, bool toFront) = 0;
  virtual void __stdcall ClearAutoloadDirs() = 0;
  virtual char* __stdcall ListAutoloadDirs() = 0;
  virtual void __stdcall AutoloadPlugins() = 0;

  virtual void __stdcall AddFunction(
    const char* name, const char* params, ApplyFunc apply, void* user_data) = 0;
  virtual void __stdcall AddFunction(
    const char* name, const char* params, ApplyFunc apply, void* user_data, const char *exportVar) = 0;
  virtual bool __stdcall FunctionExists(const char* name) = 0;
  virtual bool __stdcall InternalFunctionExists(const char* name) = 0;

  // Invoke function. Throws NotFound exception when the specified function does not exist.
  virtual AVSValue __stdcall Invoke(
    const char* name, const AVSValue args, const char* const* arg_names = 0) = 0;
  virtual AVSValue __stdcall Invoke2(
    const AVSValue& implicit_last, const char* name, const AVSValue args, const char* const* arg_names = 0) = 0;
  virtual AVSValue __stdcall Invoke3(
    const AVSValue& implicit_last,
    const PFunction& func, const AVSValue args, const char* const* arg_names = 0) = 0;

  // These versions of Invoke will return false instead of throwing NotFound().
  virtual bool __stdcall InvokeTry(
    AVSValue* result, const char* name, const AVSValue& args, const char* const* arg_names = 0) = 0;
  virtual bool __stdcall Invoke2Try(
    AVSValue* result, const AVSValue& implicit_last,
    const char* name, const AVSValue args, const char* const* arg_names = 0) = 0;
  virtual bool __stdcall Invoke3Try(
    AVSValue* result, const AVSValue& implicit_last,
    const PFunction& func, const AVSValue args, const char* const* arg_names = 0) = 0;

  // V9
  virtual bool __stdcall MakePropertyWritable(PVideoFrame* pvf) = 0;

  // Throws exception when the requested variable is not found.
  virtual AVSValue __stdcall GetVar(const char* name) = 0;

  // noThrow version of GetVar
  virtual AVSValue __stdcall GetVarDef(const char* name, const AVSValue& def = AVSValue()) = 0;

  // Returns TRUE and the requested variable. If the method fails, returns FALSE and does not touch 'val'.
  virtual bool  __stdcall GetVarTry(const char* name, AVSValue* val) const = 0;

  // Return the value of the requested variable.
  // If the variable was not found or had the wrong type,
  // return the supplied default value.
  virtual bool __stdcall GetVarBool(const char* name, bool def) const = 0;
  virtual int  __stdcall GetVarInt(const char* name, int def) const = 0;
  virtual double  __stdcall GetVarDouble(const char* name, double def) const = 0;
  virtual const char* __stdcall GetVarString(const char* name, const char* def) const = 0;
  virtual int64_t __stdcall GetVarLong(const char* name, int64_t def) const = 0;

  virtual bool __stdcall SetVar(const char* name, const AVSValue& val) = 0;
  virtual bool __stdcall SetGlobalVar(const char* name, const AVSValue& val) = 0;

  // Switch local variables
  virtual void __stdcall PushContext(int level = 0) = 0;
  virtual void __stdcall PopContext() = 0;

  // Global variable frame support
  virtual void __stdcall PushContextGlobal() = 0;
  virtual void __stdcall PopContextGlobal() = 0;

  // Allocate new video frame
  // in PNeoEnv: align parameter is no longer supported
  virtual PVideoFrame __stdcall NewVideoFrame(const VideoInfo& vi) = 0; // current device is used
  virtual PVideoFrame __stdcall NewVideoFrame(const VideoInfo& vi, const PDevice& device) = 0;
  // as above but with property sources
  virtual PVideoFrame __stdcall NewVideoFrame(const VideoInfo& vi, const PVideoFrame *prop_src) = 0; // current device is used + frame property source
  virtual PVideoFrame __stdcall NewVideoFrame(const VideoInfo& vi, const PDevice& device, const PVideoFrame* prop_src) = 0; // current device is used + frame property source

  // Frame related operations
  virtual bool __stdcall MakeWritable(PVideoFrame* pvf) = 0;
  virtual void __stdcall BitBlt(BYTE* dstp, int dst_pitch, const BYTE* srcp, int src_pitch, int row_size, int height) = 0;

  virtual PVideoFrame __stdcall Subframe(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size, int new_height) = 0;
  virtual PVideoFrame __stdcall SubframePlanar(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size,
    int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV) = 0;
  virtual PVideoFrame __stdcall SubframePlanarA(PVideoFrame src, int rel_offset, int new_pitch, int new_row_size,
    int new_height, int rel_offsetU, int rel_offsetV, int new_pitchUV, int rel_offsetA) = 0;

  // frame properties support
  virtual void __stdcall copyFrameProps(const PVideoFrame& src, PVideoFrame& dst) = 0;
  virtual const AVSMap* __stdcall getFramePropsRO(const PVideoFrame& frame) = 0;
  virtual AVSMap* __stdcall getFramePropsRW(PVideoFrame& frame) = 0;

  virtual int __stdcall propNumKeys(const AVSMap* map) = 0;
  virtual const char* __stdcall propGetKey(const AVSMap* map, int index) = 0;
  virtual int __stdcall propNumElements(const AVSMap* map, const char* key) = 0;
  virtual char __stdcall propGetType(const AVSMap* map, const char* key) = 0;

  virtual int64_t __stdcall propGetInt(const AVSMap* map, const char* key, int index, int* error) = 0;
  virtual double __stdcall propGetFloat(const AVSMap* map, const char* key, int index, int* error) = 0;
  virtual const char* __stdcall propGetData(const AVSMap* map, const char* key, int index, int* error) = 0;
  virtual int __stdcall propGetDataSize(const AVSMap* map, const char* key, int index, int* error) = 0;
  virtual PClip __stdcall propGetClip(const AVSMap* map, const char* key, int index, int* error) = 0;
  virtual const PVideoFrame __stdcall propGetFrame(const AVSMap* map, const char* key, int index, int* error) = 0;

  virtual int __stdcall propDeleteKey(AVSMap* map, const char* key) = 0;

  virtual int __stdcall propSetInt(AVSMap* map, const char* key, int64_t i, int append) = 0;
  virtual int __stdcall propSetFloat(AVSMap* map, const char* key, double d, int append) = 0;
  virtual int __stdcall propSetData(AVSMap* map, const char* key, const char* d, int length, int append) = 0;
  virtual int __stdcall propSetClip(AVSMap* map, const char* key, PClip& clip, int append) = 0;
  virtual int __stdcall propSetFrame(AVSMap* map, const char* key, const PVideoFrame& frame, int append) = 0;

  virtual const int64_t *__stdcall propGetIntArray(const AVSMap* map, const char* key, int* error) = 0;
  virtual const double *__stdcall propGetFloatArray(const AVSMap* map, const char* key, int* error) = 0;
  virtual int __stdcall propSetIntArray(AVSMap* map, const char* key, const int64_t* i, int size) = 0;
  virtual int __stdcall propSetFloatArray(AVSMap* map, const char* key, const double* d, int size) = 0;

  virtual int __stdcall propGetIntSaturated(const AVSMap* map, const char* key, int index, int* error) = 0;
  virtual float __stdcall propGetFloatSaturated(const AVSMap* map, const char* key, int index, int* error) = 0;
  virtual int __stdcall propGetDataTypeHint(const AVSMap* map, const char* key, int index, int* error) = 0; /* returns AVSPropDataTypeHint */
  virtual int __stdcall propSetDataH(AVSMap* map, const char* key, const char* d, int length, int type, int append) = 0;

  virtual AVSMap* __stdcall createMap() = 0;
  virtual void __stdcall freeMap(AVSMap* map) = 0;
  virtual void __stdcall clearMap(AVSMap* map) = 0;

  // Support functions
  virtual void* __stdcall Allocate(size_t nBytes, size_t alignment, AvsAllocType type) = 0;
  virtual void __stdcall Free(void* ptr) = 0;

  virtual bool __stdcall AcquireGlobalLock(const char* name) = 0;
  virtual void __stdcall ReleaseGlobalLock(const char* name) = 0;

  virtual char* __stdcall SaveString(const char* s, int length = -1) = 0;
  virtual char* __stdcall SaveString(const char* s, int length, bool escape) = 0;
  virtual char* Sprintf(const char* fmt, ...) = 0;
  virtual char* __stdcall VSprintf(const char* fmt, va_list val) = 0;

  __declspec(noreturn) virtual void ThrowError(const char* fmt, ...) = 0;

  virtual void __stdcall ApplyMessage(PVideoFrame* frame, const VideoInfo& vi, const char* message, int size,
    int textcolor, int halocolor, int bgcolor) = 0;
  // V12
  virtual void __stdcall ApplyMessageEx(PVideoFrame* frame, const VideoInfo& vi, const char* message, int size,
    int textcolor, int halocolor, int bgcolor, bool utf8) = 0;

  // Setting
  virtual int __stdcall SetMemoryMax(int mem) = 0;
  virtual int __stdcall SetMemoryMax(AvsDeviceType type, int index, int mem) = 0;

  virtual bool __stdcall PlanarChromaAlignment(IScriptEnvironment::PlanarChromaAlignmentMode key) = 0;
  virtual int __stdcall SetWorkingDir(const char * newdir) = 0;
  virtual void* __stdcall ManageCache(int key, void* data) = 0;

  virtual void __stdcall AtExit(ShutdownFunc function, void* user_data) = 0;
  virtual void __stdcall CheckVersion(int version = AVISYNTH_INTERFACE_VERSION) = 0;

  // Threading
  virtual void __stdcall SetFilterMTMode(const char* filter, MtMode mode, bool force) = 0;
  virtual IJobCompletion* __stdcall NewCompletion(size_t capacity) = 0;
  virtual void __stdcall ParallelJob(ThreadWorkerFuncPtr jobFunc, void* jobData, IJobCompletion* completion) = 0;

  // CUDA Support
  virtual PDevice __stdcall GetDevice(AvsDeviceType dev_type, int dev_index) const = 0;
  virtual PDevice __stdcall GetDevice() const = 0; // get current device
  virtual AvsDeviceType __stdcall GetDeviceType() const = 0;
  virtual int __stdcall GetDeviceId() const  = 0;
  virtual int __stdcall GetDeviceIndex() const  = 0;
  virtual void* __stdcall GetDeviceStream() const = 0;
  virtual void __stdcall DeviceAddCallback(void(*cb)(void*), void* user_data) = 0;

  virtual PVideoFrame __stdcall GetFrame(PClip c, int n, const PDevice& device) = 0;

};

// support interface conversion
struct PNeoEnv {
  INeoEnv* p;
  PNeoEnv() : p() { }
  PNeoEnv(IScriptEnvironment* env)
#if defined(BUILDING_AVSCORE) || defined(AVS_STATIC_LIB)
    ;
#else
  : p(AVS_LinkIsMissing(GetNeoEnv) ? 0 : AVS_linkage->GetNeoEnv(env)) { }
#endif

  int operator!() const { return !p; }
  operator void*() const { return p; }
  INeoEnv* operator->() const { return p; }
#ifdef BUILDING_AVSCORE
  inline operator IScriptEnvironment2*();
  inline operator IScriptEnvironment_Avs25* ();
  inline operator IScriptEnvironment_AvsPreV11C* ();
#else
  operator IScriptEnvironment2*() { return p->GetEnv2(); }
  operator IScriptEnvironment_Avs25* () { return p->GetEnv25(); }
  operator IScriptEnvironment_AvsPreV11C* () { return p->GetEnvPreV11C(); }
#endif
};

#endif // AVSCORE_NEOENVIRONMENT_H
