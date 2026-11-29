
SSRC
====

**SSRC** (Shibata Sample Rate Converter) is a High quality audio sample rate 
converter by `Naoki Shibata`_. This filter should result in better audio quality 
than :doc:`ResampleAudio <resampleaudio>` when converting between 44100↔48000 Hz.

    “44.1kHz sampling rate is used for a CD, and 48kHz is used for a DVD... 
    Converting between these frequencies is hard, because the ratio between 
    these two frequencies is 147:160, which are not small numbers. Accordingly, 
    we need a very long FIR filter in order not to degrade the sound quality 
    during conversion. This program utilizes FFTs to apply the FIR filter in 
    order to reduce the amount of computation.” `[1]`_

Unlike :doc:`ResampleAudio <resampleaudio>`, **SSRC** doesn't work for arbitrary 
sample rate ratios. If it cannot handle resampling between the two sample rates, 
an error is raised.


Syntax and Parameters
----------------------

::

    SSRC (clip, int samplerate, bool "fast")

.. describe:: clip

    Source clip. Supported audio sample types: 32-bit float. Use 
    :doc:`ConvertToFloat <convertaudio>` if necessary.

.. describe:: samplerate

    Target sample rate.

.. describe:: fast

    | Enable faster processing at slightly lower quality. 
    | Set this to *false* if you are doing large-ratio rate conversions (more than 
      a factor 2). 

    Default: True


Examples
--------

Downsampling to 44,1 kHz::

    AviSource("c:\file.avi") # Has 48000 audio
    SSRC(44100)


Seeking and multithreading
--------------------------

SSRC is a streaming resampler: it continues from where the previous request ended. How it serves a
request (since 3.7.7):

+------------------------------------------------+---------------------------------------------------+
| Request starts                                 | What SSRC does                                    |
+================================================+===================================================+
| where the previous one ended                   | continues                                         |
+------------------------------------------------+---------------------------------------------------+
| behind, within the last 4 seconds of output    | copies from its output history, then continues    |
+------------------------------------------------+---------------------------------------------------+
| ahead, by less than about 10 seconds           | resamples through the gap and discards it         |
+------------------------------------------------+---------------------------------------------------+
| further back, or further ahead                 | restarts one second before the request, on a      |
|                                                | sample where the input and output grids meet      |
|                                                | (for 44100 -> 48000: every 147 input = 160 output |
|                                                | samples), and resamples up to it                  |
+------------------------------------------------+---------------------------------------------------+

The output after a restart matches a sequential read up to float rounding (about -132 dB); the
history and the gap-skipping give exactly the sequential samples.

SSRC keeps one instance and runs one ``GetAudio`` at a time (a lock of its own, reported as
``MT_NICE_FILTER``: video frames pass without waiting for it). This matters when a filter requests the audio in its ``GetFrame`` under
Prefetch (e.g. an audio visualizer) while the host reads the audio too: the requests come from
different threads and positions. See :doc:`MT modes and audio <../syntax/syntax_internal_functions_multithreading_new>`.

Before and after 3.7.7, test script (5 minute 44.1 kHz stereo wav, the host reads the audio of each
frame after the frame, 3000 frames)::

    a = LwLibavAudioSource("test.wav").ConvertAudioToFloat()
    v = BlankClip(Ceil(a.AudioDuration*60)+10, 1280, 720, "RGB24", 60.0)
    AudioDub(v, a)
    DelayAudio(2.0/60)
    SSRC(32000)
    UltraVisMT()      # audio visualizer plugin: requests the audio of frame n in GetFrame
    Prefetch(8)

+---------------------------------------+---------+-------------------------+----------------------------------+
| Version                               | Time    | Memory (private)        | Host audio vs a sequential read  |
+=======================================+=========+=========================+==================================+
| 3.7.6 (MT_MULTI_INSTANCE, restarts    | 22.7 s  | 197 -> 1265 MB, 1056 MB | differs in 57% of the bytes      |
| leaked the resampler)                 |         | still held after close  |                                  |
+---------------------------------------+---------+-------------------------+----------------------------------+
| 3.7.7                                 | 13.5 s  | 270 MB, flat            | bit-identical                    |
+---------------------------------------+---------+-------------------------+----------------------------------+


Changelog
---------

+------------------+----------------------------------------------------+
| Version          | Changes                                            |
+==================+====================================================+
| AviSynth+ 3.7.7  || Fix: memory leak on every restart (seek).         |
|                  || Fix: output after a restart was shifted by up to  |
|                  |  one input sample; restarts are aligned now.       |
|                  || Fix: uninitialized filter history read.           |
|                  || 4 second output history, one GetAudio at a time.  |
+------------------+----------------------------------------------------+
| AviSynth+ <r1555 || Convert SSRC into a proper plugin (Shibatch.dll). |
|                  || SSRC no longer automatically converts input clip  |
|                  |  to Float. (2013/09/15)                            |
+------------------+----------------------------------------------------+
| AviSynth 2.5.4   | Initial Release                                    |
+------------------+----------------------------------------------------+

| Some parts of SSRC are:
| Copyright © 2001-2003, Peter Pawlowski. All rights reserved.

.. _Naoki Shibata:
    http://shibatch.sourceforge.net/
.. _[1]:
    http://shibatch.sourceforge.net/
