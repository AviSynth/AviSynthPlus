# UTF-8 scripts marked by a BOM: plan (2026-12-03), IMPLEMENTED the same day (uncommitted when written)

Implemented as below, with two changes found while testing (see §3.4 and §8). Decisions of §6: 1 yes, 2 per-file,
3 interface 14.2, 4 not needed (the user: with the UTF-8 process code page everything works already), 5 no.

Scope: `Import` and `Eval`; a UTF-8 BOM (EF BB BF) at the start of the script text marks it as UTF-8.
No new API call and no new script function or parameter. Background, current state and AvsPmod notes:
`TODO.md`, section "Planned: explicit UTF-8 scripts".

## 1. Behaviour in one paragraph

A script text that starts with a UTF-8 BOM is a UTF-8 script. Both entry points accept it: `Import` of a
file and `Eval` of a text, including a host's `Invoke("Eval", text)`. The BOM is skipped. Inside a UTF-8
script, every function call with an optional `[utf8]b` parameter that the script did not pass gets `utf8=true`.
That covers the core filters (Import, Exist, LoadPlugin, AviSource, Subtitle, ...) and third-party plugins
that declare it (ffms2 and VSFilterMod: file names, the same meaning). String literals keep their bytes: there
is no conversion. Scripts without a BOM behave exactly as now. Non-Windows is UTF-8 already, so there only the
BOM skip changes anything.

## 2. Detection and BOM skip

- `Eval` (script.cpp, `Eval`): if the text starts with EF BB BF, parse `text + 3` and set the parser's utf8 flag.
  Only at position 0; a BOM anywhere else stays the tokenizer's non-ASCII error.
  The line/column of error messages stay right: the parser gets the text after the BOM.
- `Import` (Windows): drop the "UTF-8 source files with BOM are not supported" error and pass the bytes to Eval
  unchanged, BOM included. Eval decides, so there is only one detection.
  Keep the UTF-16 LE/BE error. Also refuse UTF-32 LE (FF FE 00 00): today it hits the UTF-16 check, so only
  the error text changes.
- `Import` (POSIX branch): add the same UTF-16/32 check, so it fails with a clear message instead of the
  tokenizer error. The UTF-8 BOM works through Eval.
- Old behaviour that changes: a BOM script failed (Windows Import), or failed in the tokenizer (POSIX, and Eval
  everywhere). Nothing that works today changes.

## 3. Where the flag lives: lexical, on the parsed expression

`$ScriptName$`-style global variables are not used. They are shared by all threads, ScriptClip evaluates at
GetFrame time on other threads, and functions defined in a UTF-8 .avsi are called later from ANSI scripts.
Instead:

1. `ScriptParser` gets a `utf8` member: true when there was a BOM. Without a BOM it inherits the call context
   (point 3), so `Eval("...")` written in a UTF-8 script is UTF-8.
2. Every `ExpFunctionCall` node gets the parser's flag, and so does the implicit call in `ExpVariableReference`
   (a function name without parentheses, which goes through `InvokeTry` today). A user function body is
   parsed with its own file's flag, so it keeps it wherever it is called from.
3. `ExpFunctionCall::Evaluate` passes the flag to the internal `Invoke_` (new internal parameter; this is
   InternalEnvironment, not the public API). `Invoke_`:
   - a) after the function is selected (step 3/4, named arguments), if the flag is set, `param_types` has a
     `[utf8]b` (name case-insensitive, type `b` only) and the script did not fill it (by name or position):
     set it to true. An explicit `utf8=false` still wins.
   - b) for the duration of the call, store the flag in the per-thread environment (`env_thread`, a
     `ThreadScriptEnvironment` member; save and restore with RAII, since the call can throw. No thread_local,
     see the XP rule). A `ScriptParser` made during the call without a BOM inherits it. That covers `Eval`,
     ScriptClip, FrameEvaluate, ConditionalFilter/ConditionalSelect (they parse in their constructor, which
     runs inside that call), and `Assert(string)`.
4. The public entry points (`IScriptEnvironment::Invoke`, `InvokeTry`, used by hosts and plugins) do no
   injection and KEEP the current flag (implemented as `SCRIPT_UTF8_KEEP`; the first draft cleared it, which broke
   GRunT's ScriptClip: it wraps the core ScriptClip through env->Invoke). Consequences:
   - `Import` clears the flag around its `env->Invoke("Eval", ...)`, so each imported file's own BOM decides
     (per-file flag, like `$ScriptName$`). An ANSI .avsi imported from a UTF-8 script stays ANSI, and the reverse.
   - A host's `Eval` at top level is UTF-8 only with a BOM in the text (the flag is false there).
   - (superseded, see §8) A plugin that invokes a filter gets no `utf8=true` injected; its own strings keep today's ANSI default.
5. Runtime: the ScriptClip expression was parsed with the flag, so its nodes carry it at GetFrame.

Cost: one flag check per call, plus a scan of `param_types` only when the flag is set and the function has
a `[utf8]` parameter (the signature can be checked once per Function and cached).

## 4. Functions that return file names

`ScriptName()`, `ScriptFile()`, `ScriptDir()` (and the `$MainScript...` variables) return ANSI on Windows.
In a UTF-8 script, `ScriptDir() + "ő.avi"` mixes the two encodings, and `AviSource` gets `utf8=true`.
Proposed: inside a UTF-8 call context (point 3b), these return the Utf8 variant. The `...Utf8()` functions are
kept and unchanged. Other string results with an encoding come from functions that already have a `[utf8]b`
parameter (ListAutoloadDirs, ListAutoloadedFunctions), so 3a covers them.

## 5. Not changed, documented

- Strings stay byte strings: `StrLen`, `MidStr`, `FindStr`, `LCase`/`UCase` count and change bytes, not
  characters. The same is true in BOM-less UTF-8 scripts and on POSIX today.
- Third-party plugins without a `[utf8]b` parameter get UTF-8 bytes. On Windows they read them as ANSI, so
  non-ASCII text and paths break there, as in a BOM-less UTF-8 file now. Plugin authors: declare `[utf8]b` and
  convert with it; the script then needs no change.
- Error messages that quote script text: the encoding is left as now.

## 6. To decide

1. Point 4, ScriptName/File/Dir giving UTF-8 inside a UTF-8 script: yes (recommended) or keep ANSI.
2. Point 3.4, per-file flag for Import (recommended), or an import from a UTF-8 script inherits the flag.
3. Host detection: older versions reject the BOM, so a host must know before it prepends one. Options:
   `AVISYNTHPLUS_INTERFACE_BUGFIX_VERSION` 1 -> 2 (14.2; not a new call, like 14.1 for `_Range`), or the
   version string. Recommended: 14.2.
4. The Windows process code page 65001 (GetACP() == CP_UTF8, the Exist() fixme): treat everything as UTF-8
   like POSIX. Separate change, later.
5. Heuristic for BOM-less UTF-8: out of scope, no.

## 7. Work steps

1. Tokenizer/Eval BOM skip, Import checks (both OSes). Test: BOM file and BOM `Eval` text on Windows and POSIX
   (WSL), UTF-16/32 errors, line/column in an error message after a BOM.
2. Parser flag, `ExpFunctionCall`/`ExpVariableReference` flag, internal `Invoke_` parameter, context RAII,
   public entry points reset it.
3. `[utf8]b` injection after function selection, with the cached per-Function lookup.
4. ScriptName/File/Dir (decision 1).
5. Tests (Windows, ANSI code page 1250 or 1252 with characters outside it, e.g. CJK):
   - `Subtitle("ő 漢")`; `AviSource`/`ImageSource`/`Import`/`Exist`/`LoadPlugin` with a non-ASCII path, in a
     BOM file and in a BOM-less file (the old behaviour must stay).
   - An ANSI .avsi imported from a BOM main script, and the reverse.
   - A function from a BOM .avsi called from an ANSI script.
   - `Eval("Subtitle(""ő"")")` in a BOM script; ScriptClip with Subtitle at runtime, with Prefetch(4).
   - An explicit `utf8=false` override.
   - ffms2 `FFVideoSource` with a non-ASCII path (third-party `[utf8]b`).
   - The host path: C API `avs_invoke("Eval", BOM text)`; AVIFile/VirtualDub opens a BOM file.
6. Docs: syntax page (script encoding: BOM = UTF-8, what changes, byte strings), import.rst, eval.rst,
   plugin author note (declare `[utf8]b`), interface version table if 14.2.
   Changelog: changelist377.rst + readme_history.txt (new feature, not a bugfix).
7. AvsPmod (outside this repo): with 14.2 or later, prepend a BOM to the UTF-8 text it passes to Eval
   instead of the lossy ANSI conversion.

## 8. Implementation notes (2026-12-03)

- Text parsed later, outside the call that gave it: ScriptClip/FrameEvaluate, ConditionalFilter, ConditionalSelect
  parse at every GetFrame; WriteFile evaluates its expressions at GetFrame. They store the flag in the constructor
  (`GetScriptUtf8`) and pass it to the parser (`ScriptParser(env, text, name, caller_utf8)`) or to `Invoke_`.
- MT_MULTI_INSTANCE copies are made later from the stored FilterConstructor: it stores the flag and sets it again
  around every `InstantiateFilter`.
- `[utf8]b` injection also reaches script functions with a `bool "utf8"` parameter (their signature is the same).
- Test: scratchpad utf8bom/t.py + sub.py (ctypes C API, code page 1250, CJK names), 41 cases; WSL Linux lx.py.
- Later the same day (AvsPmod test feedback): WriteFile* and ConditionalReader got `[utf8]b`. A plain
  `WriteFile(...)` with implicit last resolves to GRunT's WriteFile (the failed lookup without last triggers the
  autoload, then plugins win), which calls the core one through the public Invoke. So §3.4 changed again (user's
  decision, general rule): the public Invoke also injects `utf8=true` when the per-thread flag is set, i.e. inside
  a call from a UTF-8 script. Hosts at top level (flag false) still get no injection. Internal core Invoke calls
  were checked: none passes its own ANSI string to a function with `[utf8]b` (autoload/AVIFile pass utf8=true).
- Bugfix found there: WriteFileEnd's Create passed (append, local, true) for (append, flush, local).

