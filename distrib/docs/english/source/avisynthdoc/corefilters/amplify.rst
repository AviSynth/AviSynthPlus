===================
Amplify / AmplifydB
===================

`Amplify`_ and `AmplifydB`_ amplify the audio of the clip by the prescribed
amount. You can specify different *amount* arguments for each channel. If there
are more arguments than there are channels, the extra ones are ignored. If there
are fewer arguments than channels, the last one is applied to the rest of the
channels.

.. _Amplify:

Amplify
-------

Amplify the audio in linear values. See the `Examples`_ section for more
information.

.. rubric:: Syntax and Parameters

::

    Amplify (clip, float amount [, float amount ]...)

.. describe:: clip

    | Source clip. Supported audio sample types: 16/32-bit integer, and 32-bit
      float.
    | Other sample types (8 and 24-bit integer) are automatically
      :doc:`converted <convertaudio>` to 32-bit float.

.. describe:: amount

    Multiply (scale) the audio by ``amount``; values are linear:

    * ``amount`` > 1.0 increases volume
    * ``amount`` < 1.0 decreases volume
    * ``amount`` = 1.0 retains the same volume
    * Negative scale factors will shift the `phase`_ by 180 degrees (i.e. invert
      the samples).

.. _AmplifydB:

AmplifydB
---------

Amplify the audio in `decibels`_. See the `Examples`_ section for more
information.

.. rubric:: Syntax and Parameters

::

    AmplifydB (clip, float amount [, float amount ]...)

.. describe:: clip

    | Source clip. Supported audio sample types: 16/32-bit integer, and 32-bit
      float.
    | Other sample types (8 and 24-bit integer) are automatically
      :doc:`converted <convertaudio>` to 32-bit float.

.. describe:: amount

    Multiply (scale) the audio by ``amount``; values are in dB (decibels):

    * ``amount`` > 0.0 increases volume
    * ``amount`` < 0.0 decreases volume
    * ``amount`` = 0.0 retains the same volume


Examples
--------

The relation between *linear* and *decibel* gain control is:

    **lin** = 10 :sup:`(dB/20)`

    **dB** = 20·log\ :sub:`10` \(**lin**)

For example,

* ``AmplifydB(  0.0)`` is equivalent to  ``Amplify(1.0)``  (no change)
* ``AmplifydB(  6.0)`` is equivalent to  ``Amplify(2.0)``  (about twice as loud)
* ``AmplifydB( -6.0)`` is equivalent to  ``Amplify(0.5)``  (about half as loud)
* ``AmplifydB( 20.0)`` is equivalent to  ``Amplify(10)``   (much louder)
* ``AmplifydB(-20.0)`` is equivalent to  ``Amplify(0.1)``  (much softer)


AmplifydB converts the dB value to a linear factor in double precision. A dB value from :doc:`AudioStats <audiostats>` gives back the exact factor: these two are the same::

    s = AudioStats(a)
    a.AmplifydB(-s["peak_db"])     # peak to 0 dBFS
    a.Amplify(1.0 / s["peak"])

More examples:

* ``AmplifydB(+3, 0)`` increases the volume of the left channel by a small amount.
* ``Amplify(-1, 1)`` inverts the phase of the left channel. See
  Wikipedia: `Out Of Phase Stereo`_.

**See Also**

* :doc:`Normalize <normalize>` - with *show=true*, can show the maximum
  amplification possible without `clipping`_.
* :doc:`AudioStats <audiostats>` - peak, RMS and other levels as numbers, also per channel.
* How the multichannels are mapped can be found in the description of
  :doc:`GetChannel <getchannel>`.


Changelog
----------

+-----------------+-----------------------------------------+
| Version         | Changes                                 |
+=================+=========================================+
| AviSynth+ 3.7.7 | AmplifydB: the dB to factor conversion  |
|                 | is calculated in double, see the first  |
|                 | table below.                            |
|                 |                                         |
|                 | Amplify, AmplifydB: the factor is kept  |
|                 | in double, each sample is multiplied in |
|                 | double and rounded once (was a 17 bit   |
|                 | fixed point factor for integer audio),  |
|                 | see the second table below.             |
+-----------------+-----------------------------------------+
| AviSynth 2.5.7  | Fixed a small memory leak in Amplify(). |
+-----------------+-----------------------------------------+
| AviSynth 1.0.0  | Added Amplify and AmplifydB filters.    |
+-----------------+-----------------------------------------+

AmplifydB precision, 3.7.7. A sine with the given peak, then ``AmplifydB(-AudioStats(a)["peak_db"])``,
the resulting peak (should be 1.0):

+--------------+---------------------------+--------------------------+
| Sine peak    | 3.7.6 (float pow)         | 3.7.7 (double pow)       |
+==============+===========================+==========================+
| 0.5          | 0.99999994                | 1.0                      |
+--------------+---------------------------+--------------------------+
| 0.3          | 1.00000012 (above full    | 1.0                      |
|              | scale: clipped when       |                          |
|              | converted to integer)     |                          |
+--------------+---------------------------+--------------------------+
| 0.123        | 1.0                       | 1.0                      |
+--------------+---------------------------+--------------------------+

How it works: before, both the dB value and 10\ :sup:`dB/20` were calculated in 32 bit float; the
float ``pow`` result can be one float step off. Now the script value (64 bit) goes into a double
``pow``, and the factor stays in double.

Sample precision, 3.7.7. A 997 Hz sine, 1 second, 48 kHz stereo (96000 samples), peak 0.99 unless
noted. "Exact" is the exact ``sample * factor``, with the factor as written in the script, rounded
half up and saturated to the integer range:

+-------------------------------+-------------------------------------+------------------+
| Script                        | 3.7.6                               | 3.7.7            |
+===============================+=====================================+==================+
| 32 bit integer, Amplify(0.7)  | 95996 samples off, up to 6488 LSB:  | exact            |
|                               | gain 0.99999564                     |                  |
+-------------------------------+-------------------------------------+------------------+
| 32 bit integer,               | up to 1739 LSB off: 0.07 dB too     | exact            |
| AmplifydB(-80)                | quiet                               |                  |
+-------------------------------+-------------------------------------+------------------+
| 32 bit integer,               | silence                             | exact (peak 7087)|
| Amplify(1.0/300000)           |                                     |                  |
+-------------------------------+-------------------------------------+------------------+
| 16 bit integer, peak 0.0001   | inverted and clipped: sample 1      | exact: 20000     |
| (sample values 0..3),         | became -16384                       |                  |
| Amplify(20000)                |                                     |                  |
+-------------------------------+-------------------------------------+------------------+
| 16 bit integer, Amplify(0.7)  | 4080 samples off by 1               | exact            |
+-------------------------------+-------------------------------------+------------------+
| 32 bit float, Amplify(0.7)    | 16400 samples off by one float step | exact            |
+-------------------------------+-------------------------------------+------------------+

How it works: before, integer audio was multiplied by a 17 bit fixed point factor,
``int(factor * 131072 + 0.5)``, then shifted right by 17. The factor was exact to 1/131072 only: a
small gain error, inaudible near 1.0, but more and more off for small factors, and 0 below
1/262144 (about -108 dB). A factor of 16384 (+84 dB) or more did not fit into the integer. Float
audio was multiplied by a float factor. Now the factor is a double, and each sample is multiplied in
double and rounded once (half up, as before). A product just below a .5 tie (within about 1e-11 at
16 bit, 5e-7 at 32 bit) rounds up, as the decimal value does: ``5 * 0.7`` is 3.4999999999999996 in
double, the result is 4, the same as 3.5 rounded. With AVX2 (x86) or NEON (ARM64), several
samples are calculated at a time, with the same result. With AVX2 Amplify is faster than before
(integer audio 2 to 4.6 times).
24 bit integer audio is converted to float first, so it was not affected; 24 bit sources come as
32 bit integer from the FFmpeg based source filters, though.

$Date: 2026/12/18 12:00:00 $

.. _phase:
    http://www.soundonsound.com/sos/apr08/articles/phasedemystified.htm
.. _decibels:
    http://en.wikipedia.org/wiki/Decibel
.. _Out Of Phase Stereo:
    http://en.wikipedia.org/wiki/Out_Of_Phase_Stereo
.. _clipping:
    http://en.wikipedia.org/wiki/Clipping_(audio)
