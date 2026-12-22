#ifndef _AVS_FILTER_CONSTRUCTOR_H
#define _AVS_FILTER_CONSTRUCTOR_H

#include "internal.h"
#include <vector>

// Function arguments (an owned, deep copied array) for isPluginAvs25 and isPluginPreV11C plugins:
// long and double converted in place to 32 bit int and float. deep: array elements as well (pre-V11 C)
void ArgsTo32bit(AVSValue& args, bool deep);
// The same for a single value (e.g. avs_invoke results)
// Both throw AvisynthError for an array of more than 32767 elements, which these plugins cannot read.
void ValueToCompat32bitNoLargeArrays(AVSValue& v, bool deep);

class FilterConstructor
{
private:
  IScriptEnvironment2* const Env;
  IScriptEnvironment_Avs25* const Env25;
  IScriptEnvironment_AvsPreV11C* const EnvPreV11C;
  const Function* const Func;
  const std::vector<AVSValue> ArgStorage;
  mutable std::vector<AVSValue> CtorArgs; // const, except for InstantiateFilter(true)
  // The call was written in a UTF-8 script: set again for every instance (MT_MULTI_INSTANCE copies are
  // made later), so a constructor that parses or stores script text sees it (GetScriptUtf8).
  const bool ScriptUtf8;

public:
  FilterConstructor(IScriptEnvironment2 * env,
    IScriptEnvironment_Avs25* env25,
    IScriptEnvironment_AvsPreV11C* envPreV11C,
    const Function *func, std::vector<AVSValue>* argStorage, std::vector<AVSValue>* ctorArgs,
    bool scriptUtf8);
  // last_use: this constructor is not called again (script functions), CtorArgs are moved, not copied
  AVSValue InstantiateFilter(bool last_use = false) const;
  AVSValue InstantiateOldPluginFilter(AVSValue& funcArgs) const; // called by InstantiateFilter

  const char* GetFilterName() const
  {
    return Func->name;
  }

  bool IsScriptFunction() const
  {
    return AVSFunction::IsScriptFunction(Func);
  }

  const Function* GetAvsFunction() const
  {
      return Func;
  }
};

#endif  // _AVS_FILTER_CONSTRUCTOR_H
