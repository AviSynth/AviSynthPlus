
DeleteFrame
===========

**DeleteFrame** is the opposite of :doc:`DuplicateFrame <duplicateframe>`.
It deletes a set of frames, given as a number of arguments. The soundtrack is
not modified, so if you use this filter to delete many frames you may get
noticeable desynchronization.

Syntax and Parameters
----------------------

::

    DeleteFrame (clip, int frame [, ...])

.. describe:: clip

    Source clip; all color formats supported.

.. describe:: frame

    Frame number(s) to delete. Note that frames are numbered starting from zero.
    If needed, use :ref:`ShowFrameNumber` before **DeleteFrame** to make sure
    the right frames are selected.

    The numbers are frame numbers of the source clip, in any order: deleting one frame
    does not renumber the others. A frame given more than once is deleted once.
    ``DeleteFrame(5, 5, 5, 1)`` deletes frames 1 and 5 (3.7.6 deleted only frame 1).
    A number outside the clip (negative, or ``FrameCount`` and above) is ignored
    (3.7.6 deleted the last frame for a number past the end, frame 0 for a negative one).


Examples
--------

Delete frames 3, 9, 21 and 42:

::

    DeleteFrame(3, 9, 21, 42)

If you want to delete a range of frames (*a* to *b*, say) along with the
corresponding portion of the soundtrack, you can do it with :doc:`Trim <trim>`,
like this:

::

    Trim(0,a-1) ++ Trim(b+1,0)

Or with :doc:`Loop <loop>`, like this:

::

    Loop(0,a,b)


Changelog
----------

+----------------+--------------------------------------+
| Version        | Changes                              |
+================+======================================+
| AviSynth 2.5.8 | Added support for multiple arguments |
+----------------+--------------------------------------+
| AviSynth+      | A repeated frame number followed by  |
| 3.7.7          | a smaller one no longer keeps a      |
|                | frame. A frame number outside the    |
|                | clip is ignored.                     |
+----------------+--------------------------------------+
