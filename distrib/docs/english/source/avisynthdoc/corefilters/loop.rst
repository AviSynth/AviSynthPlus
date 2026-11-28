
Loop
====

Loops the segment from frame *start* to frame *end* a given number of times.


Syntax and Parameters
----------------------

::

    Loop (clip, int "times", int "start", int "end")

.. describe:: clip

    Source clip.

.. describe:: times

    The number of times the loop is applied.

    Setting ``times`` to -1 loops a "very large" number of times.

    Default: -1

.. describe:: start

    The frame of the clip where the loop starts.

    Default: 0

.. describe:: end

    The frame of the clip where the loop ends.

    Default: FrameCount(clip)


Examples
--------

::

    Loop()                           # play the clip (almost) endlessly.
    Loop(times=-1)                   # play the clip (almost) endlessly.
    
    Loop(times=10)                   # play the clip ten times.
    
    Loop(times=-1, start=20, end=29) # play up to frame 19;
                                     # frames 20-29 are repeated (almost) infinite times. 
    
    Loop(times=2, start=20, end=29)  # play up to frame 19; 
                                     # play frames 20-29 two times; 
                                     # continue from frame 30 to end of clip. 
    
    Loop(times=10, start=20, end=29) # play up to frame 19; 
                                     # play frames 20-29 ten times; 
                                     # continue from frame 30 to end of clip. 
    
    Loop(times=0, start=20, end=29)  # play up to frame 19;
                                     # delete frames 20-29 (play them zero times); 
                                     # continue to end of clip. 
    
    Loop(times=1, start=20, end=29)  # play all frames normally.


Audio
-----

With video, the audio follows the frames: pass *k* of the loop starts at the audio sample of its first output
frame, *start* + *k* \* (*end* - *start* + 1), and plays the audio of the looped frames from there. When a frame is
not a whole number of samples (48000 Hz at 29.97 fps is 1601.6 samples per frame), the passes are one sample longer
or shorter in turn, and the audio stays within one sample of the video. A pass one sample longer than the looped
audio plays the next sample of the clip at its end. After the last pass, the audio continues from the end of the
loop, at the sample of that frame. Without video, the whole clip is looped (*start* and *end* cannot be given).

``Loop(1000, 2, 2)`` (one frame looped 1000 times), 29.97 fps, 48000 Hz:

+------------------------------------------+------------------------------------+-------------------------+
|                                          | 3.7.6                              | 3.7.7                   |
+==========================================+====================================+=========================+
| audio of one pass                        | 1601 samples                       | 1601 or 1602 samples    |
+------------------------------------------+------------------------------------+-------------------------+
| audio against video at the loop end      | 600 samples (12.5 ms) early        | within 1 sample         |
+------------------------------------------+------------------------------------+-------------------------+
| clip length (audio)                      | 599 samples short                  | matches the video       |
+------------------------------------------+------------------------------------+-------------------------+
| samples after the loop                   | depend on the request size         | the same for any        |
|                                          | (one request or several)           | request size            |
+------------------------------------------+------------------------------------+-------------------------+
| ``Loop()`` (endless): audio length       | one frame longer than the video    | as long as the video    |
+------------------------------------------+------------------------------------+-------------------------+

When a frame is a whole number of samples (48000 Hz at 25 fps), the output is the same as in 3.7.6.


Changelog
---------

+-----------------+------------------------------------------------------------------+
| Version         | Changes                                                          |
+=================+==================================================================+
| AviSynth+ 3.7.7 | Audio follows the frames of each pass; the same for any request  |
|                 | size; ``Loop()`` audio as long as the video.                     |
+-----------------+------------------------------------------------------------------+
