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

#ifndef __Expression_H__
#define __Expression_H__

#include <avisynth.h>
#include "../function.h"

#include <vector>
#include <atomic>

/********************************************************************
********************************************************************/


struct ReturnExprException
{
	AVSValue value;
};

/**** Base Classes ****/

class ExpArrayGet;
class ExpFunctionCall;

class Expression {
public:
  Expression() : refcnt(0) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env) = 0;
  virtual const char* GetLvalue() { return 0; }
  // parser: tell the node kinds apart without RTTI
  virtual ExpArrayGet* AsArrayGet() { return nullptr; }
  virtual ExpFunctionCall* AsFunctionCall() { return nullptr; }
  virtual ~Expression() {}

private:
  friend class PExpression;
  std::atomic<int> refcnt;
  void AddRef() { ++refcnt; }
  void Release() { if (--refcnt <= 0) delete this; }
};

class PExpression
{
public:
  PExpression() { Init(0); }
  PExpression(Expression* p) { Init(p); }
  PExpression(const PExpression& p) { Init(p.e); }
  PExpression& operator=(Expression* p) { Set(p); return *this; }
  PExpression& operator=(const PExpression& p) { Set(p.e); return *this; }
  int operator!() const { return !e; }
  operator void*() const { return e; }
  Expression* operator->() const { return e; }
  ~PExpression() { Release(); }

private:
  Expression* e;
  void Init(Expression* p) { e=p; if (e) e->AddRef(); }
  void Set(Expression* p) { if (p) p->AddRef(); if (e) e->Release(); e=p; }
  void Release() { if (e) e->Release(); }
};







/**** Object classes ****/

class ExpRootBlock : public Expression
{
public:
  ExpRootBlock(const PExpression& e) : exp(e) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression exp;
};

class ExpConstant : public Expression
{
public:
  ExpConstant(std::vector<AVSValue>* v) : val(v->data(), (int)(v->size())) {} // array of AVSValue*
  ExpConstant(AVSValue v) : val(v) {}
  ExpConstant(int i) : val(i) {}
  ExpConstant(int64_t i) : val(i) {}
  ExpConstant(float f) : val(f) {}
  ExpConstant(double f) : val(f) {}
  ExpConstant(const char* s) : val(s) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env) {
    AVS_UNUSED(env);
    return val; }

private:
  friend class ExpNegative;
  const AVSValue val;
};


class ExpSequence : public Expression
{
public:
  ExpSequence(const PExpression& _a, const PExpression& _b) : a(_a), b(_b) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);
private:
  const PExpression a, b;
};


class ExpExceptionTranslator : public Expression
{
public:
  ExpExceptionTranslator(const PExpression& _exp) : exp(_exp) {}
  AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression exp;
  void TrapEval(AVSValue&, unsigned &excode, IScriptEnvironment*);
};


class ExpTryCatch : public ExpExceptionTranslator
{
public:
  ExpTryCatch(const PExpression& _try_block, const char* _id, const PExpression& _catch_block)
    : ExpExceptionTranslator(_try_block), id(_id), catch_block(_catch_block) {}
  AVSValue Evaluate(IScriptEnvironment* env);

private:
  const char* const id;
  const PExpression catch_block;
};

class ExpLine : public ExpExceptionTranslator
{
public:
  ExpLine(const PExpression& _exp, const char* _filename, int _line)
    : ExpExceptionTranslator(_exp), filename(_filename), line(_line) {}
  AVSValue Evaluate(IScriptEnvironment* env);

private:
  const char* const filename;
  const int line;
};


class ExpBlockConditional : public Expression
{
public:
  ExpBlockConditional(const PExpression& _If, const PExpression& _Then, const PExpression& _Else)
   : If(_If), Then(_Then), Else(_Else) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression If, Then, Else;
};


class ExpWhileLoop : public Expression
{
public:
  ExpWhileLoop(const PExpression& _condition, const PExpression& _body)
   : condition(_condition), body(_body) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression condition, body;
};


class ExpForLoop : public Expression
{
public:
  ExpForLoop(const char* const _id, const PExpression& _init, const PExpression& _limit,
             const PExpression& _step, const PExpression& _body)
   : id(_id), init(_init), limit(_limit), step(_step), body(_body) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const char* const id;
  const PExpression init, limit, step, body;
};

class ExpBreak : public Expression
{
public:
  ExpBreak() {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);
};

class ExpContinue : public Expression
{
public:
  ExpContinue() {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);
};

class ExpConditional : public Expression
{
public:
  ExpConditional(const PExpression& _If, const PExpression& _Then, const PExpression& _Else)
   : If(_If), Then(_Then), Else(_Else) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression If, Then, Else;
};

class ExpReturn : public Expression
{
public:
	ExpReturn(PExpression value) : value(value) {}
	virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
	const PExpression value;
};



/**** Operator classes ****/

class ExpOr : public Expression
{
public:
  ExpOr(const PExpression& _a, const PExpression& _b) : a(_a), b(_b) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression a, b;
};


class ExpAnd : public Expression
{
public:
  ExpAnd(const PExpression& _a, const PExpression& _b) : a(_a), b(_b) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression a, b;
};


class ExpEqual : public Expression
{
public:
  ExpEqual(const PExpression& _a, const PExpression& _b) : a(_a), b(_b) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression a, b;
};


class ExpLess : public Expression
{
public:
  ExpLess(const PExpression& _a, const PExpression& _b) : a(_a), b(_b) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression a, b;
};


class ExpPlus : public Expression
{
public:
  ExpPlus(const PExpression& _a, const PExpression& _b) : a(_a), b(_b) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression a, b;
};


class ExpDoublePlus : public Expression
{
public:
  ExpDoublePlus(const PExpression& _a, const PExpression& _b) : a(_a), b(_b) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression a, b;
};


class ExpMinus : public Expression
{
public:
  ExpMinus(const PExpression& _a, const PExpression& _b) : a(_a), b(_b) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression a, b;
};


class ExpMult : public Expression
{
public:
  ExpMult(const PExpression& _a, const PExpression& _b) : a(_a), b(_b) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression a, b;
};


class ExpDiv : public Expression
{
public:
  ExpDiv(const PExpression& _a, const PExpression& _b) : a(_a), b(_b) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression a, b;
};


class ExpMod : public Expression
{
public:
  ExpMod(const PExpression& _a, const PExpression& _b) : a(_a), b(_b) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression a, b;
};


class ExpNegate : public Expression
{
public:
  ExpNegate(const PExpression& _e) : e(_e) {}
virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression e;
};


class ExpNot : public Expression
{
public:
  ExpNot(const PExpression& _e) : e(_e) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const PExpression e;
};


class ExpVariableReference : public Expression
{
public:
  ExpVariableReference(const char* _name, bool _utf8 = false) : name(_name), utf8(_utf8) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

  virtual const char* GetLvalue() { return name; }

private:
  const char* const name;
  const bool utf8; // written in a UTF-8 script: an argless function call gets utf8=true (Invoke_)
};


class ExpAssignment : public Expression
{
public:
  ExpAssignment(const char* _lhs, const PExpression& _rhs) : lhs(_lhs), rhs(_rhs), withret(false) {}
  ExpAssignment(const char* _lhs, const PExpression& _rhs, bool wr) : lhs(_lhs), rhs(_rhs), withret(wr) {}

  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const char* const lhs;
  PExpression rhs;
  bool withret;
};


class ExpGlobalAssignment : public Expression
{
public:
  ExpGlobalAssignment(const char* _lhs, const PExpression& _rhs) : lhs(_lhs), rhs(_rhs) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  const char* const lhs;
  PExpression rhs;
};


class ExpFunctionCall : public Expression
{
public:
  ExpFunctionCall( const char* _name, const PExpression& _func, PExpression* _arg_exprs,
                   const char** _arg_expr_names, int _arg_expr_count, bool _oop_notation, bool _utf8 = false );
  ~ExpFunctionCall(void);

  virtual AVSValue Evaluate(IScriptEnvironment* env);

  // The accessors below serve the a = ArraySet(a, ...) family rewrite (TryArrayCallRewrite in
  // scriptparser.cpp) and its fallback (ExpArrayModify): the parser inspects the call, the
  // in-place node keeps it and runs it again when the in-place path cannot be used.
  virtual ExpFunctionCall* AsFunctionCall() { return this; }
  // Function name; the rewrite checks it is one of ArraySet/ArrayAdd/ArrayIns/ArrayDel, and
  // ExpArrayModify whether a plugin, script function or function variable overrides it.
  // nullptr if the function comes from an expression (f(x) where f is a function value).
  const char* GetName() const { return name; }
  // The written arguments, without the implicit last. With oop notation (a.ArraySet(v, i))
  // the object is argument 0, so a = a.ArraySet(...) is recognized like a = ArraySet(a, ...).
  int GetArgCount() const { return arg_expr_count; }
  const PExpression& GetArg(int i) const { return arg_exprs[i]; }
  // A call with a named argument is not rewritten: the in-place node passes positional ones only.
  bool HasArgNames() const;
  // The same call with arguments already evaluated: args[0] is reserved for the implicit last,
  // args[1..GetArgCount()] are the arguments. Needs a named function (GetName() != nullptr).
  // ExpArrayModify's fallback: the right side and the indexes are evaluated once, so a = ArraySet(a, f(), i)
  // does not call f() twice; the lookup and error messages are those of Evaluate (shared CallEvaluated).
  AVSValue CallWithArgs(IScriptEnvironment* env, std::vector<AVSValue>& args);

private:
  const char* const name;
  PExpression func;
  PExpression* arg_exprs;
  const char** arg_expr_names;
  const int arg_expr_count;
  const bool oop_notation;
  const bool utf8; // written in a UTF-8 script: unfilled [utf8]b parameters get true (Invoke_)
};


// a[i, j][k] read. Every bracket pair is a group of indexes, an int indexes an array, a string looks up
// a key in a dictionary style array ([[key, value], ...]). A group is one ArrayGet call (the old meaning).
// When the base is a plain variable and ArrayGet is the built-in one, the element is read in place:
// only the element is copied, not the whole array (a variable reference would deep-copy all of it).
class ExpArrayGet : public Expression
{
public:
  ExpArrayGet(const PExpression& _base, bool _utf8) : base(_base), utf8(_utf8), append_marker(false) {}
  // one bracket pair; count == 0 is a[] (append, assignment target only)
  void AddGroup(const PExpression* idx, int count);
  virtual AVSValue Evaluate(IScriptEnvironment* env);

  virtual ExpArrayGet* AsArrayGet() { return this; }
  const char* GetBaseName() { return base->GetLvalue(); } // plain variable name, else nullptr
  bool HasAppendMarker() const { return append_marker; }
  const std::vector<PExpression>& GetIndexes() const { return indexes; }

private:
  AVSValue CallArrayGet(IScriptEnvironment* env, AVSValue& cur, const AVSValue* idx, int count);
  PExpression base;
  std::vector<PExpression> indexes; // all groups, in order
  std::vector<int> group_sizes;
  const bool utf8;
  bool append_marker;
};


// ArraySize(a) and ArraySort(a) (also a.ArraySize(), a.ArraySort()) of a plain variable: read from the stored
// array, without the copies of the array that passing it as an argument makes. ArraySize copies nothing,
// ArraySort only its result. The original call runs when the function is overridden (plugin, script function,
// function variable), when the variable is not found (an argless function of that name) or not an array, and
// when ArraySort finds mixed types: same result and error messages as before.
class ExpArrayQuery : public Expression
{
public:
  enum { Q_SIZE = 0, Q_SORT = 1 };
  ExpArrayQuery(int _kind, const char* _var, const PExpression& _call) : kind(_kind), var(_var), call(_call) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);
  // the wrapped call, so a = ArraySort(a) is recognized by the in-place rewrite as well
  virtual ExpFunctionCall* AsFunctionCall() { return call->AsFunctionCall(); }

private:
  const int kind;
  const char* const var;
  PExpression call;
};


// In-place array element change of a variable:
//   a[i, j] = v / a[i] := v / a["key"] = v / a[] = v / a[i][] = v (append) / global a[i] = v
// and the rewritten statements a = ArraySet(a, ...), ArrayAdd, ArrayIns, ArrayDel, ArraySort (legacy != nullptr).
// Order: the right side, then the indexes, then the variable. The right side is always an owned copy,
// so a[2, 3] = a[3] and a[0] = a are safe. The stored array has no other owner (arrays are deep-copied),
// so changing it in place is invisible except through the variable itself.
class ExpArrayModify : public Expression
{
public:
  enum { OP_SET = 0, OP_APPEND = 1, OP_INSERT = 2, OP_DELETE = 3, OP_SORT = 4 };
  ExpArrayModify(int _op, const char* _name, const std::vector<PExpression>& _indexes, const PExpression& _value,
    bool _is_global, bool _withret, const PExpression& _legacy)
    : op(_op), name(_name), indexes(_indexes), value(_value), is_global(_is_global), withret(_withret), legacy(_legacy) {}
  virtual AVSValue Evaluate(IScriptEnvironment* env);

private:
  bool LegacyArgsMatch(const std::vector<AVSValue>& idx) const;
  void CallLegacy(IScriptEnvironment* env, AVSValue& val, std::vector<AVSValue>& idx);
  void Store(IScriptEnvironment* env, const AVSValue& v);
  const int op;
  const char* const name;
  std::vector<PExpression> indexes;
  PExpression value; // empty for OP_DELETE and OP_SORT
  const bool is_global;
  const bool withret; // := returns the assigned value
  PExpression legacy; // the original ArraySet/ArrayAdd/ArrayIns/ArrayDel/ArraySort call of a rewritten statement
};


class ExpLegacyFunctionDefinition : public Expression {
public:
  virtual AVSValue Evaluate(IScriptEnvironment* env) { return AVSValue(); }
};


class ExpFunctionWrapper : public Expression
{
public:
  ExpFunctionWrapper(const char* name);
  virtual AVSValue Evaluate(IScriptEnvironment* env);
private:
  PFunction func;
  const char* const name;
};


class ExpFunctionDefinition : public Expression
{
public:
  ExpFunctionDefinition(const PExpression& _body,
    const char* _name, const char* _param_types,
    const bool* _param_floats, const char** _param_names, int param_count,
    const char** _var_names, int _var_count,
    const char* filename, int line);
  ~ExpFunctionDefinition() {
    delete[]param_floats;
    delete[]param_names;
    delete[]var_names;
  }

  virtual AVSValue Evaluate(IScriptEnvironment* env);

//private:
  const PExpression body;
  const char* name;
  const char* param_types;
  bool* param_floats;
  const char** param_names;
  int var_count;
  const char** var_names;

  const char* filename;
  int line;
};


class FunctionInstance : public IFunction
{
public:
  FunctionInstance(ExpFunctionDefinition* pdef, IScriptEnvironment* env);
  virtual ~FunctionInstance();
  virtual const char* ToString(IScriptEnvironment* env);
  virtual const char* GetLegacyName() { return nullptr; }
  virtual const Function* GetDefinition() { return &data; }
  virtual CaptureVars GetCaptures() {
    CaptureVars ret = { pdef->var_count, pdef->var_names, var_data };
    return ret;
  }
  AVSValue Execute(AVSValue& args, IScriptEnvironment* env); // args: this call's own copy, moved into the parameters
  static AVSValue Execute_(AVSValue args, void* user_data, IScriptEnvironment* env);

private:
  Function data;
  ExpFunctionDefinition* pdef;
  PExpression pdef_ref;
  AVSValue *var_data;
};


#endif  // __Expression_H_
