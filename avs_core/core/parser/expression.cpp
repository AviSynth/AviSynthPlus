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


#include "expression.h"
#include "script.h"
#include "../exception.h"
#include "../internal.h"
#include "../InternalEnvironment.h"
#include "../vartable.h"
#ifdef AVS_WINDOWS
#include <avs/win.h>
#else
#include <avs/posix.h>
#endif
#include <cassert>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cmath>
#include <vector>


class BreakStmtException
{
};

class ContinueStmtException
{
};

// 64 bit integer arithmetic with defined wrap-around on overflow (two's complement), through unsigned.
// Signed overflow is undefined behavior in C++, the compiler may assume it never happens.
// unsigned integer overflow is 100% well-defined
static inline int64_t WrapAdd(int64_t a, int64_t b) { return (int64_t)((uint64_t)a + (uint64_t)b); }
static inline int64_t WrapSub(int64_t a, int64_t b) { return (int64_t)((uint64_t)a - (uint64_t)b); }
static inline int64_t WrapMul(int64_t a, int64_t b) { return (int64_t)((uint64_t)a * (uint64_t)b); }
static inline int64_t WrapNeg(int64_t a) { return (int64_t)(0 - (uint64_t)a); }

AVSValue ExpRootBlock::Evaluate(IScriptEnvironment* env)
{
  AVSValue retval;

  try {
    retval = exp->Evaluate(env);
  }
  catch (ReturnExprException &e) {
    retval = std::move(e.value); // the exception object is ours, nothing else reads it
  }

  return retval;
}

AVSValue ExpSequence::Evaluate(IScriptEnvironment* env)
{
    AVSValue last = a->Evaluate(env);
    if (last.IsClip()) env->SetVar("last", last);
    return b->Evaluate(env);
}

AVSValue ExpExceptionTranslator::Evaluate(IScriptEnvironment* env)
{
  try {
    SehGuard seh_guard;
    return exp->Evaluate(env);
  }
  catch (const IScriptEnvironment::NotFound&) {
    throw;
  }
  catch (const AvisynthError&) {
    throw;
  }
  catch (const BreakStmtException&) {
    throw;
  }
  catch (const ContinueStmtException&) {
    throw;
  }
  catch (const ReturnExprException&) {
    throw;
  }
  catch (const SehException &seh) {
    if (seh.m_msg)
      env->ThrowError(seh.m_msg);
    else
      env->ThrowError("Evaluate: System exception - 0x%x", seh.m_code);
  }
  catch (...) {
    env->ThrowError("Evaluate: Unhandled C++ exception!");
  }
  return 0;
}


AVSValue ExpTryCatch::Evaluate(IScriptEnvironment* env)
{
  AVSValue result;
  try {
    return ExpExceptionTranslator::Evaluate(env);
  }
  catch (const AvisynthError &ae) {
    env->SetVar(id, ae.msg);
    return catch_block->Evaluate(env);
  }
}


AVSValue ExpLine::Evaluate(IScriptEnvironment* env)
{
  try {
    return ExpExceptionTranslator::Evaluate(env);
  }
  catch (const AvisynthError &ae) {
    env->ThrowError("%s\n(%s, line %d)", ae.msg, filename, line);
  }
  return 0;
}

AVSValue ExpBlockConditional::Evaluate(IScriptEnvironment* env)
{
  AVSValue result;
  env->GetVarTry("last", &result);

  AVSValue cond = If->Evaluate(env);
  if (!cond.IsBool())
    env->ThrowError("if: condition must be boolean (true/false)");
  if (cond.AsBool())
  {
    if (Then) // note: "Then" can also be NULL if its block is empty
      result = Then->Evaluate(env);
  }
  else if (Else) // note: "Else" can also be NULL if its block is empty
    result = Else->Evaluate(env);

  if (result.IsClip())
    env->SetVar("last", result);

  return result;
}

AVSValue ExpWhileLoop::Evaluate(IScriptEnvironment* env)
{
  AVSValue result;
  env->GetVarTry("last", &result);

  AVSValue cond;
  do {
    cond = condition->Evaluate(env);
    if (!cond.IsBool())
      env->ThrowError("while: condition must be boolean (true/false)");

    if (!cond.AsBool())
      break;

    if (body)
    {
      try
      {
        result = body->Evaluate(env);
        if (result.IsClip())
          env->SetVar("last", result);
      }
      catch(const BreakStmtException&)
      {
        AVSValue result2;
        env->GetVarTry("last", &result2);
        if (result2.IsClip())
          result = result2;
        break;
      }
      catch (const ContinueStmtException&)
      {
        AVSValue result2;
        env->GetVarTry("last", &result2);
        if (result2.IsClip())
          result = result2;
      }
    }
  }
  while (true);

  return result;
}

AVSValue ExpForLoop::Evaluate(IScriptEnvironment* env)
{
  const AVSValue initVal = init->Evaluate(env),
                 limitVal = limit->Evaluate(env),
                 stepVal = step->Evaluate(env);

  if (!initVal.IsInt())
    env->ThrowError("for: initial value must be int");
  if (!limitVal.IsInt())
    env->ThrowError("for: final value must be int");
  if (!stepVal.IsInt())
    env->ThrowError("for: step value must be int");
  if (stepVal.AsLong() == 0)
    env->ThrowError("for: step value must be non-zero");

  const int64_t iLimit = limitVal.AsLong();
  const int64_t iStep = stepVal.AsLong();
  int64_t i = initVal.AsLong();

  AVSValue result;
  env->GetVarTry("last", &result);

  env->SetVar(id, initVal);
  while (iStep > 0 ? i <= iLimit : i >= iLimit)
  {
    if (body)
    {
      try
      {
        result = body->Evaluate(env);
        if (result.IsClip())
          env->SetVar("last", result);
      }
      catch(const BreakStmtException&)
      {
        AVSValue result2;
        env->GetVarTry("last", &result2);
        if (result2.IsClip())
          result = result2;
        break;
      }
      catch (const ContinueStmtException&)
      {
        AVSValue result2;
        env->GetVarTry("last", &result2);
        if (result2.IsClip())
          result = result2;
      }
    }

    AVSValue idVal = env->GetVar(id); // may have been updated in body
    if (!idVal.IsInt())
      env->ThrowError("for: loop variable '%s' has been assigned a non-int value", id);
    i = idVal.AsLong();
    // the next value would overflow: it would be beyond any limit, the loop is finished
    // (a wrapped-around value would be within the limit again: endless loop)
    if (iStep > 0 ? i > INT64_MAX - iStep : i < INT64_MIN - iStep)
      break;
    i += iStep;
    // store back to smaller type
    if (i >= INT_MIN && i <= INT_MAX)
      env->SetVar(id, (int)i);
    else
      env->SetVar(id, i);
  }
  return result;  // overall result is that of final body evaluation (if any)
}

AVSValue ExpBreak::Evaluate(IScriptEnvironment* env)
{
  throw BreakStmtException();
}

AVSValue ExpContinue::Evaluate(IScriptEnvironment* env)
{
  throw ContinueStmtException();
}

AVSValue ExpConditional::Evaluate(IScriptEnvironment* env)
{
  AVSValue cond = If->Evaluate(env);
  if (!cond.IsBool())
    env->ThrowError("Evaluate: left of `?' must be boolean (true/false)");
  return (cond.AsBool() ? Then : Else)->Evaluate(env);
}

AVSValue ExpReturn::Evaluate(IScriptEnvironment* env)
{
  ReturnExprException ret;
  ret.value = value->Evaluate(env);
  throw ret;
}



/**** Operators ****/

AVSValue ExpOr::Evaluate(IScriptEnvironment* env)
{
  AVSValue x = a->Evaluate(env);
  if (!x.IsBool())
    env->ThrowError("Evaluate: left operand of || must be boolean (true/false)");
  if (x.AsBool())
    return x;
  AVSValue y = b->Evaluate(env);
  if (!y.IsBool())
    env->ThrowError("Evaluate: right operand of || must be boolean (true/false)");
  return y;
}


AVSValue ExpAnd::Evaluate(IScriptEnvironment* env)
{
  AVSValue x = a->Evaluate(env);
  if (!x.IsBool())
    env->ThrowError("Evaluate: left operand of && must be boolean (true/false)");
  if (!x.AsBool())
    return x;
  AVSValue y = b->Evaluate(env);
  if (!y.IsBool())
    env->ThrowError("Evaluate: right operand of && must be boolean (true/false)");
  return y;
}


// Float compare operands for == and <.
// When either side is a 32 bit float, both are rounded to float, so that e.g. 2.6f (a plugin result)
// equals the 64 bit double script constant 2.6 and 2.6f < 2.6 is not true. Rounding never reverses
// the order, it only can make two close values equal.
// Values out of the float range (and NaN) are not rounded, they would become inf: compared in double.
// Otherwise (double, int, long) the compare is done in double.
static void GetCompareFloats(const AVSValue& x, const AVSValue& y, double& fx, double& fy)
{
  fx = x.AsFloat();
  fy = y.AsFloat();
  if ((x.IsFloatfStrict() || y.IsFloatfStrict()) && std::fabs(fx) <= FLT_MAX && std::fabs(fy) <= FLT_MAX) {
    fx = (float)fx;
    fy = (float)fy;
  }
}

AVSValue ExpEqual::Evaluate(IScriptEnvironment* env)
{
  AVSValue x = a->Evaluate(env);
  AVSValue y = b->Evaluate(env);
  if (x.IsBool() && y.IsBool()) {
    return x.AsBool() == y.AsBool();
  }
  else if (x.IsInt() && y.IsInt()) { // true for any 32/64 bit data
    return x.AsLong() == y.AsLong(); // work with 64 bits
  }
  else if (x.IsFloat() && y.IsFloat()) {
    double fx, fy;
    GetCompareFloats(x, y, fx, fy);
    return fx == fy;
  }
  else if (x.IsClip() && y.IsClip()) {
    return x.AsClip() == y.AsClip();
  }
  else if (x.IsString() && y.IsString()) {
    return !lstrcmpi(x.AsString(), y.AsString());
  }
  else if (x.IsFunction() && y.IsFunction()) {
    return x.AsFunction() == y.AsFunction();
  }
  else {
    env->ThrowError("Evaluate: operands of `==' and `!=' must be comparable");
    return 0;
  }
}


AVSValue ExpLess::Evaluate(IScriptEnvironment* env)
{
  AVSValue x = a->Evaluate(env);
  AVSValue y = b->Evaluate(env);
  if (x.IsInt() && y.IsInt()) { // true for any 32/64 bit data
    return x.AsLong() < y.AsLong(); // work with 64 bits
  }
  else if (x.IsFloat() && y.IsFloat()) {
    double fx, fy;
    GetCompareFloats(x, y, fx, fy);
    return fx < fy;
  }
  else if (x.IsString() && y.IsString()) {
    return _stricmp(x.AsString(),y.AsString()) < 0 ? true : false;
  }
  else {
    env->ThrowError("Evaluate: operands of `<' and friends must be string or numeric");
    return 0;
  }
}

AVSValue ExpPlus::Evaluate(IScriptEnvironment* env)
{
  AVSValue x = a->Evaluate(env);
  AVSValue y = b->Evaluate(env);
  if (x.IsClip() && y.IsClip()) {
    AVSValue arg[3] = { x, y, 0 };
    return env->Invoke("UnalignedSplice", AVSValue(arg, 3));
  }
  else if (x.IsInt() && y.IsInt()) { // they are true for any 32/64 bits inside
    int64_t result = WrapAdd(x.AsLong(), y.AsLong());
    // keep the smaller type
    if (result >= INT_MIN && result <= INT_MAX)
      return (int)result;
    return result;
  }
  else if (x.IsFloatfStrict() && y.IsFloatfStrict())
    return x.AsFloatf() + y.AsFloatf();
  else if (x.IsFloat() && y.IsFloat())
    return x.AsFloat() + y.AsFloat(); // AsFloat returns double
  else if (x.IsString() && y.IsString())
    return env->Sprintf("%s%s", x.AsString(), y.AsString());
  else {
    env->ThrowError("Evaluate: operands of `+' must both be numbers, strings, or clips");
    return 0;
  }
}


AVSValue ExpDoublePlus::Evaluate(IScriptEnvironment* env)
{
  AVSValue x = a->Evaluate(env);
  AVSValue y = b->Evaluate(env);
 if (x.IsClip() && y.IsClip()) {
    AVSValue arg[3] = { x, y, 0 };
    return env->Invoke("AlignedSplice", AVSValue(arg, 3));
  }
  else {
    env->ThrowError("Evaluate: operands of `++' must be clips");
    return 0;
  }
}


AVSValue ExpMinus::Evaluate(IScriptEnvironment* env)
{
  AVSValue x = a->Evaluate(env);
  AVSValue y = b->Evaluate(env);
  if (x.IsInt() && y.IsInt()) { // they are true for any 32/64 bits inside
    int64_t result = WrapSub(x.AsLong(), y.AsLong());
    // keep the smaller type
    if (result >= INT_MIN && result <= INT_MAX)
      return (int)result;
    return result;
  }
  else if (x.IsFloatfStrict() && y.IsFloatfStrict())
    return x.AsFloatf() - y.AsFloatf();
  else if (x.IsFloat() && y.IsFloat())
    return x.AsFloat() - y.AsFloat(); // AsFloat returns double
  else {
    env->ThrowError("Evaluate: operands of `-' must be numeric");
    return 0;
  }
}


AVSValue ExpMult::Evaluate(IScriptEnvironment* env)
{
  AVSValue x = a->Evaluate(env);
  AVSValue y = b->Evaluate(env);
  if (x.IsInt() && y.IsInt()) { // they are true for any 32/64 bits inside
    int64_t result = WrapMul(x.AsLong(), y.AsLong());
    // keep the smaller type
    if (result >= INT_MIN && result <= INT_MAX)
      return (int)result;
    return result;
  }
  else if (x.IsFloatfStrict() && y.IsFloatfStrict())
    return x.AsFloatf() * y.AsFloatf();
  else if (x.IsFloat() && y.IsFloat())
    return x.AsFloat() * y.AsFloat(); // AsFloat returns double
  else {
    env->ThrowError("Evaluate: operands of `*' must be numeric");
    return 0;
  }
}


AVSValue ExpDiv::Evaluate(IScriptEnvironment* env)
{
  AVSValue x = a->Evaluate(env);
  AVSValue y = b->Evaluate(env);
  if (x.IsInt() && y.IsInt()) { // they are true for any 32/64 bits inside
    if (y.AsLong() == 0)
      env->ThrowError("Evaluate: division by zero");
    if (x.AsLong() == INT64_MIN && y.AsLong() == -1) // UB, a hardware exception on x86
      env->ThrowError("Evaluate: integer overflow in division");
    int64_t result = x.AsLong() / y.AsLong();
    // keep the smaller type
    if (result >= INT_MIN && result <= INT_MAX)
      return (int)result;
    return result;
  }
  else if (x.IsFloatfStrict() && y.IsFloatfStrict())
    return x.AsFloatf() / y.AsFloatf();
  else if (x.IsFloat() && y.IsFloat())
    return x.AsFloat() / y.AsFloat(); // AsFloat returns double
  else {
    env->ThrowError("Evaluate: operands of `/' must be numeric");
    return 0;
  }
}


AVSValue ExpMod::Evaluate(IScriptEnvironment* env)
{
  AVSValue x = a->Evaluate(env);
  AVSValue y = b->Evaluate(env);
  if (x.IsInt() && y.IsInt()) { // they are true for any 32/64 bits inside
    if (y.AsLong() == 0)
      env->ThrowError("Evaluate: division by zero");
    if (y.AsLong() == -1) // x % -1 is always 0; INT64_MIN % -1 would be UB, a hardware exception on x86
      return 0;
    int64_t result = x.AsLong() % y.AsLong();
    // keep the smaller type
    if (result >= INT_MIN && result <= INT_MAX)
      return (int)result;
    return result;
  }
  else {
    env->ThrowError("Evaluate: operands of `%%' must be integers");
    return 0;
  }
}


AVSValue ExpNegate::Evaluate(IScriptEnvironment* env)
{
  AVSValue x = e->Evaluate(env);
  if (x.IsInt()) { // true for any 32/64 bits inside
    // Note: In the old 32-bit integer case, the special value -(INT_MIN) resulted in a negative value
    // instead of a positive number.
    // This change in version 11 is not 100% compatible with the old behavior.
    int64_t result = WrapNeg(x.AsLong()); // -INT64_MIN wraps to INT64_MIN
    // keep the smaller type
    if (result >= INT_MIN && result <= INT_MAX)
      return (int)result;
    return result;
  }
  else if (x.IsFloatfStrict())
    return -x.AsFloatf();
  else if (x.IsFloat())
    return -x.AsFloat(); // AsFloat returns double
  else {
    env->ThrowError("Evaluate: unary minus can only by used with numbers");
    return 0;
  }
}


AVSValue ExpNot::Evaluate(IScriptEnvironment* env)
{
  AVSValue x = e->Evaluate(env);
  if (x.IsBool())
    return !x.AsBool();
  else {
    env->ThrowError("Evaluate: operand of `!' must be boolean (true/false)");
    return 0;
  }
}


AVSValue ExpVariableReference::Evaluate(IScriptEnvironment* env)
{
  AVSValue result;

  // first look for a genuine variable
  // Don't add a cache to this one, it's a Var
  if (env->GetVarTry(name, &result)) {
    return result;
  }
  else {
    // Swap order to match ::Call below -- Gavino Jan 2010

    // next look for an argless function
    // (internal Invoke_, same as InvokeTry, but it passes on whether this script is UTF-8)
    InternalEnvironment* env2 = static_cast<InternalEnvironment*>(env);
    if (!env2->Invoke_(&result, AVSValue(), name, nullptr, AVSValue(0, 0), nullptr, utf8 ? 1 : 0))
    {
      // finally look for a single-arg function taking implicit "last"
      AVSValue last;
      if (!env->GetVarTry("last", &last) || !env2->Invoke_(&result, AVSValue(), name, nullptr, last, nullptr, utf8 ? 1 : 0))
      {
        // and we are giving a last chance, the variable may exist here after the avsi autoload mechanism
        if (env->GetVarTry(name, &result)) {
          return result;
        }
        env->ThrowError("I don't know what '%s' means.", name);
        return 0;
      }
    }
  }

  return result;
}


AVSValue ExpAssignment::Evaluate(IScriptEnvironment* env)
{
  AVSValue val = rhs->Evaluate(env);
  static_cast<InternalEnvironment*>(env)->SetVarMove(lhs, val, false); // no copy of the value
  if (withret) {
    AVSValue last;
    AVSValue result;

    if (!env->GetVarTry("last", &last) || !env->InvokeTry(&result, lhs, last))
    {
      // and we are giving a last chance, the variable may exist here after the avsi autoload mechanism
      if (env->GetVarTry(lhs, &result)) {
        return result;
      }
      env->ThrowError("I don't know what '%s' means.", lhs);
      return 0;
    }
  }
  return AVSValue();
}


AVSValue ExpGlobalAssignment::Evaluate(IScriptEnvironment* env)
{
  AVSValue val = rhs->Evaluate(env);
  static_cast<InternalEnvironment*>(env)->SetVarMove(lhs, val, true); // no copy of the value
  return AVSValue();
}


ExpFunctionCall::ExpFunctionCall( const char* _name, const PExpression& _func, PExpression* _arg_exprs,
                   const char** _arg_expr_names, int _arg_expr_count, bool _oop_notation, bool _utf8 )
  : name(_name), func(_func), arg_expr_count(_arg_expr_count), oop_notation(_oop_notation), utf8(_utf8)
{
  arg_exprs = new PExpression[arg_expr_count];
  arg_expr_names = new const char*[arg_expr_count];
  for (int i=0; i<arg_expr_count; ++i) {
    arg_exprs[i] = _arg_exprs[i];
    arg_expr_names[i] = _arg_expr_names[i];
  }
}

ExpFunctionCall::~ExpFunctionCall(void)
{
  delete[] arg_exprs;
  delete[] arg_expr_names;
}

// The rare end of CallEvaluated: no function matched the arguments. One more try with the implicit last inside the
// argument array, else the error. Apart from CallEvaluated, whose stack frame is there at every nested call.
static AVS_NOINLINE AVSValue RetryWithLastOrThrow(IScriptEnvironment* env, const char* real_name, const Function* real_func,
  const AVSValue& eval_result, std::vector<AVSValue>& args, const char* const* arg_expr_names, int arg_expr_count,
  bool utf8, bool retry)
{
  if (retry)
  {
    // Give a final chance with a forced implicite last trial for functions like "Animate"
    // which has with-clip and clipless function signatures.
    // For cases when clipless signature is found but during instantiating a function
    // inside its internal expression parameter fails to intantiate without a clip input
    // and it turnes out that the signature with implicit_last would work.
    try
    {
      std::vector<const char *> arg_expr_names2(arg_expr_count + 1);
      for (int a = 0; a < arg_expr_count; ++a)
        arg_expr_names2[a + 1] = arg_expr_names[a];
      arg_expr_names2[0] = nullptr;
      // with impicite_last inside the array
      AVSValue result;
      if (static_cast<InternalEnvironment*>(env)->Invoke_(&result, AVSValue(),
        real_name, real_func, AVSValue(args.data(), arg_expr_count + 1), arg_expr_names2.data(), utf8 ? 1 : 0))
        return result;
    }
    catch (const IScriptEnvironment::NotFound&) {}
  }

  if (real_name == nullptr) {
    // anonymous function
    env->ThrowError("Script error: Invalid arguments to %s.",
      eval_result.AsFunction()->ToString(env));
  }
  else {
    AVSValue var;
    if (env->GetVarTry(real_name, &var) && var.IsFunction() && var.AsFunction()->GetLegacyName()) {
      real_name = var.AsFunction()->GetLegacyName();
    }
    env->ThrowError(env->FunctionExists(real_name) ?
      "Script error: Invalid arguments to function '%s'." :
      "Script error: There is no function named '%s'.", real_name);
  }

  assert(0);  // we should never get here
  return 0;
}

// The function call part of ExpFunctionCall::Evaluate, with the arguments already evaluated.
// args[0] is reserved for the implicit last, args[1..arg_expr_count] are the arguments.
// eval_result: the function value when real_name came from it (kept alive during the call).
static AVSValue CallEvaluated(IScriptEnvironment* env, const char* real_name, const Function* real_func,
  const AVSValue& eval_result, std::vector<AVSValue>& args, const char* const* arg_expr_names, int arg_expr_count,
  bool oop_notation, bool utf8)
{
  InternalEnvironment* env2 = static_cast<InternalEnvironment*>(env);

  args[0] = oop_notation ? AVSValue() : env2->GetVarDef("last");
  bool notfound = false;
  // The arguments are moved into the array, not copied, and Invoke_ may move them on (args_moved).
  // When they are still there (no function matched, or a retry may follow), they go back for the second try.
  AVSValue arg_array = AVSValue::ArrayFromMoved(args.data() + 1, arg_expr_count);
  bool args_moved = false;
  try
  { // Invoke can always throw by calling a constructor of a filter that throws
    // first give args with implicite_last as a separate parameter
    // and w/o implicit_last in the args array
    AVSValue result;
    if (env2->Invoke_(&result, args[0],
      real_name, real_func, arg_array, arg_expr_names, utf8 ? 1 : 0, &args_moved))
      return result;
  }
  catch (const IScriptEnvironment::NotFound&) {
    notfound = !args_moved; // used up (a script function was called): no retry, the error below
  }
  AVSValue* moved = arg_array.ArrayDataMutable();
  for (int a = 0; a < arg_expr_count; ++a)
    args[a + 1] = std::move(moved[a]);

  return RetryWithLastOrThrow(env, real_name, real_func, eval_result, args, arg_expr_names, arg_expr_count, utf8,
    notfound && args[0].IsClip());
}


AVSValue ExpFunctionCall::Evaluate(IScriptEnvironment* env)
{
  const char* real_name = name;
  const Function* real_func = nullptr;
  AVSValue eval_result; // function must be exist until the function call ends
  if (real_name == nullptr) {
    // if name is not given, evaluate expression to get the function
    eval_result = func->Evaluate(env);
    if (!eval_result.IsFunction()) {
        env->ThrowError(
          "Script error: '%s' cannot be called. Give me a function!",
        GetAVSTypeName(eval_result));
    }
    //auto& func = eval_result.AsFunction(); // c++ strict conformance: cannot Convert PFunction to PFunction&
    const PFunction& func = eval_result.AsFunction();
    real_name = func->GetLegacyName();
    real_func = func->GetDefinition();
  }

  assert(real_name || real_func);

  // Keep an entry at the beginning: 0th is implicite_last
  std::vector<AVSValue> args(arg_expr_count+1, AVSValue());
  for (int a = 0; a < arg_expr_count; ++a)
    args[a + 1] = arg_exprs[a]->Evaluate(env);

  return CallEvaluated(env, real_name, real_func, eval_result, args, arg_expr_names, arg_expr_count, oop_notation, utf8);
}

bool ExpFunctionCall::HasArgNames() const
{
  for (int i = 0; i < arg_expr_count; ++i)
    if (arg_expr_names[i]) return true;
  return false;
}

AVSValue ExpFunctionCall::CallWithArgs(IScriptEnvironment* env, std::vector<AVSValue>& args)
{
  assert(name != nullptr && (int)args.size() == arg_expr_count + 1);
  return CallEvaluated(env, name, nullptr, AVSValue(), args, arg_expr_names, arg_expr_count, oop_notation, utf8);
}


/**** In-place array access (ExpArrayGet, ExpArrayModify) ****/

namespace {

enum {
  AE_OK = 0, AE_NOT_ARRAY, AE_RANGE, AE_KEY_NOT_FOUND, AE_DICT_FORMAT, AE_BAD_INDEX, AE_SIZE_LIMIT, AE_SORT_TYPES
};

struct ArrayError {
  int code = AE_OK;
  int level = 0; // number of indexes applied before the failing one
  int index = 0;
  int size = 0;
  const char* key = nullptr;
};

// The position of the [key, value] pair in a dictionary style array (case insensitive),
// -1: not found, -2: an element before the match is not a [string, any] pair (as ArrayGet and ArraySet check).
static int FindKey(const AVSValue& dict, const char* key)
{
  const int size = dict.ArraySize();
  for (int i = 0; i < size; i++) {
    const AVSValue& pair = dict[i];
    if (!pair.IsArray() || pair.ArraySize() < 2)
      return -2;
    if (pair[0].IsString() && !lstrcmpi(pair[0].AsString(), key))
      return i;
  }
  return -1;
}

// Follows idx[0..count-1] from cur, cur ends on the addressed element. Every level must exist.
static int Walk(AVSValue*& cur, const AVSValue* idx, int count, ArrayError& err)
{
  for (int l = 0; l < count; l++) {
    err.level = l;
    if (!cur->IsArray())
      return err.code = AE_NOT_ARRAY;
    AVSValue* data = cur->ArrayDataMutable();
    if (idx[l].IsString()) {
      const int f = FindKey(*cur, idx[l].AsString());
      if (f == -2)
        return err.code = AE_DICT_FORMAT;
      if (f < 0) {
        err.key = idx[l].AsString();
        return err.code = AE_KEY_NOT_FOUND;
      }
      cur = data[f].ArrayDataMutable() + 1; // the value of the pair
    }
    else if (idx[l].IsInt()) {
      const int i = idx[l].AsInt();
      if (i < 0 || i >= cur->ArraySize()) {
        err.index = i;
        err.size = cur->ArraySize();
        return err.code = AE_RANGE;
      }
      cur = &data[i];
    }
    else
      return err.code = AE_BAD_INDEX;
  }
  return AE_OK;
}

// Grows (delta = 1: *in goes to pos) or shrinks (delta = -1: the element at pos goes to *out) one array level.
// The elements are moved, not copied.
static int Resize(AVSValue& arr, int pos, int delta, AVSValue* in, AVSValue* out, ArrayError& err)
{
  const int size = arr.ArraySize();
  const int new_size = size + delta;
  if (new_size > AVSValue::ArrayMaxSize) {
    err.size = size;
    return err.code = AE_SIZE_LIMIT;
  }
  AVSValue* old = arr.ArrayDataMutable();
  AVSValue* fresh = AVSValue::ArrayStorageNew(new_size);
  if (delta > 0) {
    for (int j = 0; j < pos; j++) fresh[j].SwapContent(old[j]);
    fresh[pos].SwapContent(*in);
    for (int j = pos; j < size; j++) fresh[j + 1].SwapContent(old[j]);
  }
  else {
    for (int j = 0; j < pos; j++) fresh[j].SwapContent(old[j]);
    out->SwapContent(old[pos]);
    for (int j = pos + 1; j < size; j++) fresh[j - 1].SwapContent(old[j]);
  }
  arr.ArrayReplaceStorage(fresh, new_size); // the old storage holds only emptied values now
  return AE_OK;
}

struct PeekCtx {
  const AVSValue* idx;
  int count;
  AVSValue result;
};

// VarAccessFn: copies the addressed element only. 0 = done, else not handled here (the caller falls back
// to ArrayGet, which gives the error message).
static int ArrayPeekFn(AVSValue& var, void* p)
{
  PeekCtx* c = static_cast<PeekCtx*>(p);
  ArrayError err;
  AVSValue* cur = &var;
  if (Walk(cur, c->idx, c->count - 1, err) != AE_OK || !cur->IsArray())
    return 1;
  const AVSValue& last = c->idx[c->count - 1];
  if (last.IsString()) {
    const int f = FindKey(*cur, last.AsString());
    if (f == -2)
      return 1;
    c->result = f < 0 ? AVSValue() : (*cur)[f][1]; // a missing key gives undefined, as ArrayGet(a, "key")
    return 0;
  }
  if (!last.IsInt())
    return 1;
  const int i = last.AsInt();
  if (i < 0 || i >= cur->ArraySize())
    return 1;
  c->result = (*cur)[i];
  return 0;
}

struct QueryCtx {
  int kind;
  AVSValue result;
};

// VarAccessFn for ExpArrayQuery: 0 = done, else not handled here (the caller runs the original call,
// which gives the result or the error message).
static int ArrayQueryFn(AVSValue& var, void* p)
{
  QueryCtx* c = static_cast<QueryCtx*>(p);
  if (!var.IsArray())
    return 1;
  const int size = var.ArraySize();
  if (c->kind == ExpArrayQuery::Q_SIZE) {
    c->result = size;
    return 0;
  }
  std::vector<std::pair<const AVSValue*, int>> order;
  if (ArraySortOrder(var, order) != ARRAYSORT_OK)
    return 1;
  // the result is the only copy: built in place, as AVSValue(elements, size) would copy each element again
  AVSValue result(nullptr, 0);
  if (size > 0) {
    AVSValue* sorted = AVSValue::ArrayStorageNew(size);
    for (int i = 0; i < size; i++)
      sorted[i] = *order[i].first;
    result.ArrayReplaceStorage(sorted, size);
  }
  c->result.SwapContent(result);
  return 0;
}

struct ModifyCtx {
  int op;
  const AVSValue* idx;
  int count;
  AVSValue* value;  // OP_SET/APPEND/INSERT: moved in, holds the replaced content afterwards
  AVSValue* pair;   // OP_SET with a string key: the prebuilt [key, value] pair, moved in
  AVSValue garbage; // OP_DELETE: the removed element
  ArrayError err;
};

// VarAccessFn: the change itself. Every check comes before the first change, so on an error nothing is
// changed. Whatever is replaced or removed is moved out to the context, and it is released by the caller,
// after the variable table lock (a clip release can run filter destructors).
static int ArrayModifyFn(AVSValue& var, void* p)
{
  ModifyCtx* c = static_cast<ModifyCtx*>(p);
  ArrayError& err = c->err;
  if (c->op == ExpArrayModify::OP_SORT) {
    // a = ArraySort(a): the elements are moved to their sorted places, nothing is copied
    if (!var.IsArray())
      return err.code = AE_NOT_ARRAY;
    std::vector<std::pair<const AVSValue*, int>> order;
    if (ArraySortOrder(var, order) != ARRAYSORT_OK)
      return err.code = AE_SORT_TYPES;
    const int size = var.ArraySize();
    if (size == 0)
      return AE_OK;
    AVSValue* old = var.ArrayDataMutable();
    AVSValue* sorted = AVSValue::ArrayStorageNew(size);
    for (int i = 0; i < size; i++)
      sorted[i].SwapContent(old[order[i].second]);
    var.ArrayReplaceStorage(sorted, size); // the old storage holds only emptied values now
    return AE_OK;
  }
  const int path = c->op == ExpArrayModify::OP_APPEND ? c->count : c->count - 1;
  AVSValue* cur = &var;
  if (Walk(cur, c->idx, path, err) != AE_OK)
    return err.code;
  err.level = path;
  if (!cur->IsArray())
    return err.code = AE_NOT_ARRAY;
  const int size = cur->ArraySize();
  AVSValue* data = cur->ArrayDataMutable();
  if (c->op == ExpArrayModify::OP_APPEND)
    return Resize(*cur, size, 1, c->value, nullptr, err);

  const AVSValue& last = c->idx[path];
  if (last.IsString()) {
    if (c->op != ExpArrayModify::OP_SET && c->op != ExpArrayModify::OP_DELETE)
      return err.code = AE_BAD_INDEX;
    const int f = FindKey(*cur, last.AsString());
    if (f == -2)
      return err.code = AE_DICT_FORMAT;
    if (c->op == ExpArrayModify::OP_DELETE)
      return f < 0 ? AE_OK : Resize(*cur, f, -1, nullptr, &c->garbage, err); // missing key: no-op
    if (f >= 0) {
      data[f].SwapContent(*c->pair); // replace the whole pair, as ArraySet(a, v, "key")
      return AE_OK;
    }
    return Resize(*cur, size, 1, c->pair, nullptr, err); // append [key, value]
  }
  if (!last.IsInt())
    return err.code = AE_BAD_INDEX;
  const int i = last.AsInt();
  const int max_pos = c->op == ExpArrayModify::OP_INSERT ? size : size - 1;
  if (i < 0 || i > max_pos) {
    err.index = i;
    err.size = size;
    return err.code = AE_RANGE;
  }
  if (c->op == ExpArrayModify::OP_SET) {
    data[i].SwapContent(*c->value);
    return AE_OK;
  }
  if (c->op == ExpArrayModify::OP_INSERT)
    return Resize(*cur, i, 1, c->value, nullptr, err);
  return Resize(*cur, i, -1, nullptr, &c->garbage, err);
}

} // namespace


void ExpArrayGet::AddGroup(const PExpression* idx, int count)
{
  assert(!append_marker);
  if (count == 0) {
    append_marker = true;
    return;
  }
  for (int i = 0; i < count; i++)
    indexes.push_back(idx[i]);
  group_sizes.push_back(count);
}

// one ArrayGet call per group on an already evaluated array, as before the in-place read existed
AVSValue ExpArrayGet::CallArrayGet(IScriptEnvironment* env, AVSValue& cur, const AVSValue* idx, int count)
{
  int pos = 0;
  for (int g : group_sizes) {
    std::vector<AVSValue> args(g + 2);
    std::vector<const char*> names(g + 1, nullptr);
    args[1] = cur;
    for (int i = 0; i < g; i++)
      args[i + 2] = idx[pos + i];
    pos += g;
    cur = CallEvaluated(env, "ArrayGet", nullptr, AVSValue(), args, names.data(), g + 1, true, utf8);
  }
  assert(pos == count);
  return cur;
}

AVSValue ExpArrayGet::Evaluate(IScriptEnvironment* env)
{
  if (append_marker)
    env->ThrowError("Script error: array indexing must have at least one index");
  InternalEnvironment* env2 = static_cast<InternalEnvironment*>(env);
  const int count = (int)indexes.size();
  std::vector<AVSValue> idx(count);
  const char* var = base->GetLvalue();
  if (var && !env2->IsBuiltinOverridden("ArrayGet")) {
    for (int i = 0; i < count; i++)
      idx[i] = indexes[i]->Evaluate(env);
    PeekCtx ctx{ idx.data(), count, AVSValue() };
    if (env2->VarAccess(var, VarTable::ACCESS_READ, ArrayPeekFn, &ctx) == 0)
      return ctx.result;
    // not a variable (e.g. an argless function), or an error: ArrayGet gives the result or the message
    AVSValue cur = base->Evaluate(env);
    return CallArrayGet(env, cur, idx.data(), count);
  }
  // the old evaluation order: the base, then each group's indexes before its ArrayGet call
  AVSValue cur = base->Evaluate(env);
  int pos = 0;
  for (int g : group_sizes) {
    for (int i = pos; i < pos + g; i++)
      idx[i] = indexes[i]->Evaluate(env);
    std::vector<AVSValue> args(g + 2);
    std::vector<const char*> names(g + 1, nullptr);
    args[1] = cur;
    for (int i = 0; i < g; i++)
      args[i + 2] = idx[pos + i];
    pos += g;
    cur = CallEvaluated(env, "ArrayGet", nullptr, AVSValue(), args, names.data(), g + 1, true, utf8);
  }
  return cur;
}


AVSValue ExpArrayQuery::Evaluate(IScriptEnvironment* env)
{
  InternalEnvironment* env2 = static_cast<InternalEnvironment*>(env);
  ExpFunctionCall* c = call->AsFunctionCall();
  if (!env2->IsBuiltinOverridden(c->GetName())) {
    QueryCtx ctx{ kind, AVSValue() };
    if (env2->VarAccess(var, VarTable::ACCESS_READ, ArrayQueryFn, &ctx) == 0)
      return ctx.result;
  }
  return call->Evaluate(env);
}


bool ExpArrayModify::LegacyArgsMatch(const std::vector<AVSValue>& idx) const
{
  // the built-in signatures: ArraySet "..i+" and "..s", ArrayAdd "..i*", ArrayIns "..i+", ArrayDel ".i+" and ".s",
  // ArraySort "."
  const int count = (int)idx.size();
  if (op == OP_SORT)
    return count == 0;
  if (count == 1 && idx[0].IsString())
    return op == OP_SET || op == OP_DELETE;
  if (count == 0 && op != OP_APPEND)
    return false;
  for (const AVSValue& v : idx)
    if (!v.IsInt())
      return false;
  return true;
}

void ExpArrayModify::Store(IScriptEnvironment* env, const AVSValue& v)
{
  if (is_global)
    env->SetGlobalVar(name, v);
  else
    env->SetVar(name, v);
}

// the original statement with the evaluated arguments: a copy of the array goes to the built-in function
void ExpArrayModify::CallLegacy(IScriptEnvironment* env, AVSValue& val, std::vector<AVSValue>& idx)
{
  ExpFunctionCall* call = legacy->AsFunctionCall();
  std::vector<AVSValue> args(call->GetArgCount() + 1);
  int k = 1;
  args[k++] = call->GetArg(0)->Evaluate(env); // the array, as the original call reads it
  if (op != OP_DELETE && op != OP_SORT)
    args[k++] = val;
  for (const AVSValue& v : idx)
    args[k++] = v;
  assert(k == (int)args.size());
  Store(env, call->CallWithArgs(env, args));
}

AVSValue ExpArrayModify::Evaluate(IScriptEnvironment* env)
{
  InternalEnvironment* env2 = static_cast<InternalEnvironment*>(env);
  ExpFunctionCall* call = legacy ? legacy->AsFunctionCall() : nullptr;
  if (call && env2->IsBuiltinOverridden(call->GetName())) {
    // not the built-in function: the original statement, unchanged
    Store(env, legacy->Evaluate(env));
    return AVSValue();
  }

  // The right side, then the indexes, then the variable (the order of Python). The rewritten
  // a = ArraySet(a, v, i) evaluated a first: it differs only if evaluating v or i changes the variable a.
  AVSValue val;
  if (value)
    val = value->Evaluate(env);
  const int count = (int)indexes.size();
  std::vector<AVSValue> idx(count);
  for (int i = 0; i < count; i++)
    idx[i] = indexes[i]->Evaluate(env);

  if (call && !LegacyArgsMatch(idx)) {
    CallLegacy(env, val, idx); // the built-in function gives the result or the message
    return AVSValue();
  }

  AVSValue ret;
  if (withret)
    ret = val;

  // a string key set moves a prebuilt [key, value] pair in
  AVSValue pair;
  const bool keyed_set = op == OP_SET && count > 0 && idx[count - 1].IsString();
  if (keyed_set) {
    AVSValue elems[2] = { idx[count - 1], AVSValue() };
    pair = AVSValue(elems, 2);
    pair.ArrayDataMutable()[1].SwapContent(val);
  }

  ModifyCtx ctx{ op, idx.data(), count, &val, &pair, AVSValue(), ArrayError() };
  const int scope = is_global ? VarTable::ACCESS_GLOBAL : VarTable::ACCESS_LOCAL;
  int r = env2->VarAccess(name, scope, ArrayModifyFn, &ctx);
  if (r == AE_OK)
    return ret; // val, pair and ctx.garbage are released here, after the lock

  if (call) {
    // not in the scope the result is stored to (e.g. read from the global scope into a local variable),
    // or an error: the original statement gives the same result or message as before
    if (keyed_set)
      pair.ArrayDataMutable()[1].SwapContent(val); // nothing was changed: take the value back
    CallLegacy(env, val, idx);
    return AVSValue();
  }

  if (r < 0) {
    // the a[i] = v syntax on a variable from another scope: change a copy, store it as a = ArraySet(a, ...) would
    AVSValue copy;
    if (!env->GetVarTry(name, &copy))
      env->ThrowError("I don't know what '%s' means.", name);
    r = ArrayModifyFn(copy, &ctx);
    if (r == AE_OK) {
      Store(env, copy);
      return ret;
    }
  }

  const ArrayError& e = ctx.err;
  switch (r) {
  case AE_NOT_ARRAY:
    if (e.level == 0)
      env->ThrowError("Script error: array element assignment: '%s' is not an array", name);
    env->ThrowError("Script error: array element assignment: '%s': index #%d is applied to a value that is not an array", name, e.level + 1);
  case AE_RANGE:
    env->ThrowError("Script error: array element assignment: '%s': index %d out of range (array size is %d)", name, e.index, e.size);
  case AE_KEY_NOT_FOUND:
    env->ThrowError("Script error: array element assignment: '%s': key \"%s\" not found", name, e.key);
  case AE_DICT_FORMAT:
    env->ThrowError("Script error: array element assignment: '%s': a key lookup needs an array of [string, any] elements", name);
  case AE_SIZE_LIMIT:
    env->ThrowError("Script error: array element assignment: '%s': the array size limit (%d) is reached", name, AVSValue::ArrayMaxSize);
  default:
    env->ThrowError("Script error: array element assignment: '%s': an index must be an integer or a string", name);
  }
  return AVSValue();
}


class WrappedFunction : public IFunction
{
public:
  WrappedFunction(const char* const name)
    : name(name) { }
  virtual const char* ToString(IScriptEnvironment* env) {
    return env->Sprintf("Wrapped Function: %s", name);
  }
  virtual const char* GetLegacyName() { return name; }
  virtual const Function* GetDefinition() { return nullptr; }
  virtual CaptureVars GetCaptures() { return CaptureVars(); }

private:
  const char* const name;
};

ExpFunctionWrapper::ExpFunctionWrapper(const char* name)
  : func(new WrappedFunction(name)), name(name) { }

AVSValue ExpFunctionWrapper::Evaluate(IScriptEnvironment* env) {
  AVSValue result;
  if (env->GetVarTry(name, &result) && result.IsFunction()) {
    // if reference variable exists, returns it
    return result;
  }
  return func;
}


ExpFunctionDefinition::ExpFunctionDefinition(
  const PExpression& body,
  const char* name, const char* param_types,
  const bool* _param_floats, const char** _param_names, int param_count,
  const char** _var_names, int var_count,
  const char* filename, int line)
  : body(body)
  , name(name)
  , param_types(param_types)
  , param_floats(nullptr)
  , param_names(nullptr)
  , var_count(var_count)
  , var_names(nullptr)
  , filename(filename)
  , line(line)
{
  param_floats = new bool[param_count];
  memcpy(param_floats, _param_floats, param_count * sizeof(const bool));

  param_names = new const char*[param_count];
  memcpy(param_names, _param_names, param_count * sizeof(const char*));

  if (var_count > 0) {
    var_names = new const char*[var_count];
    memcpy(var_names, _var_names, var_count * sizeof(const char*));
  }
}

AVSValue ExpFunctionDefinition::Evaluate(IScriptEnvironment* env)
{
  AVSValue func = PFunction(new FunctionInstance(this, env));
  if (name == nullptr) {
    return func;
  }
  env->SetGlobalVar(name, func);
  return AVSValue();
}



FunctionInstance::FunctionInstance(ExpFunctionDefinition* pdef, IScriptEnvironment* env)
  : data(), pdef(pdef), pdef_ref(pdef), var_data(nullptr)
{
  data.apply = Execute_;

  if (pdef->name) {
    std::string cn("_");
    cn.append(pdef->name);
    data.name = pdef->name;
    data.canon_name = env->SaveString(cn.c_str());
  }

  data.param_types = pdef->param_types;
  data.user_data = this;
  data.dll_path = nullptr;

  if (pdef->var_count > 0) {
    AVSValue result;
    var_data = new AVSValue[pdef->var_count];
    for (int i = 0; i < pdef->var_count; ++i) {
      if (!env->GetVarTry(pdef->var_names[i], &result)) {
        env->ThrowError("No variable named '%s'", pdef->var_names[i]);
      }
      var_data[i] = result;
    }
  }
}
FunctionInstance::~FunctionInstance() {
  delete[] var_data;
}

const char* FunctionInstance::ToString(IScriptEnvironment* env)
{
  if (pdef->name) {
    return env->Sprintf("Function: %s defined at %s, line %d", pdef->name, pdef->filename, pdef->line);
  }
  else {
    return env->Sprintf("Function: defined at %s, line %d", pdef->filename, pdef->line);
  }
}

AVSValue FunctionInstance::Execute(AVSValue& args, IScriptEnvironment* env)
{
  env->PushContext();
  for (int i = 0; i < pdef->var_count; ++i) {
    env->SetVar(pdef->var_names[i], var_data[i]); // captured: copied, the function can be called again
  }
  if (!args.IsArray())
    args = AVSValue(&args, 1); // (always an array from Invoke_; args[i] of a single value is the value)
  AVSValue* argv = args.ArrayDataMutable();
  for (int i = 0; i<args.ArraySize(); ++i) {
    // Same as in ScriptFunction::Execute and AVSValue FunctionInstance::Execute

    // int/long args passed to float parameters are converted to 64 bit double.
    // Not to 32 bit float: then arithmetic between two such parameters would be done in float.
    if (pdef->param_floats[i] && argv[i].IsInt())
      argv[i] = AVSValue((double)argv[i].AsLong());
    static_cast<InternalEnvironment*>(env)->SetVarMove(pdef->param_names[i], argv[i], false);
  }

  AVSValue result;
  try {
    result = pdef->body->Evaluate(env);
  }
  catch (...) {
    env->PopContext();
    throw;
  }

  env->PopContext();
  return result;
}

AVSValue FunctionInstance::Execute_(AVSValue args, void* user_data, IScriptEnvironment* env)
{
  FunctionInstance* self = (FunctionInstance*)user_data;
  return self->Execute(args, env);
}
