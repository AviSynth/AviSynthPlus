
SelectRangeEvery
================

**SelectRangeEvery** selects *length* number of frames *every* n frames, 
starting from frame *offset*.


Syntax and Parameters
----------------------

::

    SelectRangeEvery (clip, int "every", int "length", int "offset", bool "audio")

.. describe:: clip

    Source clip.

.. describe:: every

    Frame selection interval.

    Default: 1500

.. describe:: length

    Frame selection length; how many frames to select.

    Default: 50

.. describe:: offset

    Frame selection offset.

    Default: 0

.. describe:: audio

    Audio processing; set it to false to keep the original audio.
    With true each selected range keeps its own audio: range *k* (output frames
    *k* * *length* ...) plays the audio of input frames *offset* + *k* * *every* ...,
    starting at the audio sample of its first frame. The output does not depend
    on how the audio is requested.

    Default: true


Examples
--------

**SelectRangeEvery** with default settings selects 50 frames every 1500 frames, 
starting with first selection at frame 0. ::

    SelectRangeEvery(clip, every=1500, length=50, offset=0)

Selects the frames 0 to 13, 280 to 293, 560 to 573, etc. ::

    SelectRangeEvery(clip, every=280, length=14, offset=0)

Selects the frames 2 to 15, 282 to 295, 562 to 575, etc. ::

    SelectRangeEvery(clip, every=280, length=14, offset=2)


Changelog
---------

+-----------------+------------------------------------------------------------+
| Version         | Changes                                                    |
+=================+============================================================+
| AviSynth+ 3.7.7 || Fix: audio of a request starting inside a frame (up to a  |
|                 |  frame of skipped audio played); audio drift when a range  |
|                 |  is not a whole number of samples (29.97 fps, 48000 Hz).   |
+-----------------+------------------------------------------------------------+
| AviSynth 2.5.5  | Added ``audio`` parameter.                                 |
+-----------------+------------------------------------------------------------+

$Date: 2022/02/05 18:54:28 $

