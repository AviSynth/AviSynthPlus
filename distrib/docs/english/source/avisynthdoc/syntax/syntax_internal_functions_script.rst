
AviSynth Syntax - Script functions
==================================

They provide AviSynth script information.

-   ScriptName   |   v2.60   |   ScriptName()

Returns the as entered path and filename of the loaded script as a string.

*Examples:*
::

    name = ScriptName() # name = "F:\Directory\Tmp\..\video.avs"

-   ScriptFile   |   v2.60   |   ScriptFile()

Returns the resolved filename of the loaded script as a string.

*Examples:*
::

    file = ScriptFile() # name = "video.avs"

-   ScriptDir   |   v2.60   |   ScriptDir()

Returns the resolved path of the loaded script as a string.

*Examples:*
::

    folder = ScriptDir() # name = "F:\Directory"

-   ScriptNameUtf8, ScriptFileUtf8, ScriptDirUtf8   |   AVS+ r2487   |   ScriptNameUtf8()

The same, UTF-8 encoded. On Windows ScriptName, ScriptFile and ScriptDir give the ANSI (system code page)
form, where characters outside the code page are lost.

Since 3.7.7, in a UTF-8 script (one that starts with a BOM, see
:ref:`script encoding <syntax-script-encoding>`) ScriptName, ScriptFile and ScriptDir return the UTF-8
form as well, so ``ScriptDir() + "file.avi"`` stays one encoding.

--------

Back to :doc:Internal functions <syntax_internal_functions>`.

$Date: 2011/04/17 03:58:18 $
