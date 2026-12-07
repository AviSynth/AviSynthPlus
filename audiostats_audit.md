# AudioStats and shared audio scanner audit

Date: 2026-11-14

## Scope

Reviewed the working-tree implementation of `scan_audio`, `AudioStats_Create`,
and its `Normalize` integration in `avs_core\core\audio.cpp`, against:

- `distrib\docs\english\source\avisynthdoc\corefilters\audiostats.rst`
- `distrib\docs\english\source\avisynthdoc\corefilters\normalize.rst`

Also checked the relevant audio conversions, Amplify gain handling, script
division behavior, and AVSValue array ownership.

Line references below describe the working tree at the time of this audit.
No implementation or documentation fixes were applied as part of the audit.

## Summary

For ordinary finite audio, the scanner's extrema, peak position, RMS, mean,
clipped counts, and per-channel aggregation matched independent calculations
on the supplied AVI. Histogram-based loose peaks satisfied the documented
approximation.

Four P2 issues and one additional documentation issue were identified.
The supplied AVI did not trigger the four edge cases.

## Findings

### 1. P2: Infinity unexpectedly terminates a full-track scan

Location: `avs_core\core\audio.cpp:1274`, called by
`AudioStats_Create` at approximately line 1368.

AudioStats passes `INFINITY` as `stop_peak` to request a complete scan.
However, the scanner uses:

```cpp
if (pk >= stop_peak)
  stop = true;
```

An infinite input sample makes `pk` infinite, so the comparison succeeds.
The scanner finishes the current block and skips the rest of the track.
Consequently, statistics that depend on later samples are incomplete.

Reproduction using the exact scanner source with a fake float clip:

- Mono float audio, 524,289 samples.
- First sample: positive infinity.
- Intermediate samples: 0.25.
- Last sample: -2.0.
- Result: only 524,288 samples scanned; minimum reported as 0.25 instead of -2.0;
  clipped count reported as 1 instead of 2.

Recommended correction: explicitly disable early stopping for full scans,
rather than relying on infinity as an unreachable peak. For example, guard
the early-stop comparison with a finite-stop condition. Define or document
how non-finite input samples should affect statistics; the current full-track
promise must not silently become a partial scan.

### 2. P2: Normalize can stop before the actual int16 peak

Location: `avs_core\core\audio.cpp:1451-1452`.

Normalize stops scanning int16 audio when the absolute peak reaches
`32767.0f / 32768.0f`. This is not the largest possible absolute int16
amplitude: a later -32768 sample has normalized amplitude 1.0.

Reproduction using the exact scanner source:

- Mono int16 audio, 1,048,577 samples.
- First sample: 32767.
- Intermediate samples: 0.
- Last sample: -32768.
- Normalize's scan reports peak 0.999969482422 at sample 0.
- AudioStats' complete scan reports peak 1.0 at sample 1,048,576.

The resulting Normalize gain is slightly too large, and its displayed peak
position can be wrong. It also contradicts the newly documented equivalence
between Normalize and amplification derived from AudioStats.

This retains an existing Normalize shortcut rather than introducing an
entirely new behavior, but it remains incorrect in the shared-scanner
integration.

Recommended correction: use 1.0f as the int16 stopping threshold. Once
absolute amplitude 1.0 is found, no later int16 sample can exceed it.

### 3. P2: A loose peak near zero can overflow the documented gain

Locations:

- `avs_core\core\audio.cpp:1292-1298`
- `distrib\docs\english\source\avisynthdoc\corefilters\audiostats.rst:218-221`

The histogram returns the upper edge of the selected bin. When the selected
bin contains zero, this produces a tiny positive level instead of zero if
the actual overall peak is nonzero.

Reproduction using the exact scanner and histogram helper:

- Mono float audio, 100,000 samples.
- One sample at 1.0; all other samples zero.
- Threshold: 0.001%, allowing the single click to be ignored.
- Returned loose peak: approximately 4.5917748079e-41.
- The documented `0.98 / loose_peak` gain is approximately 2.13425100533e40.
- Converting that gain to Amplify's float factor produces infinity.

The histogram result follows its stated upper-bin-edge convention; the
problem is that this convention is unsafe as an unguarded normalization
denominator for sparse audio. Amplify's parameter validation checks the
script's double value before its conversion to float, so this finite double
gain is not rejected at that stage.

Recommended correction: handle the zero bin explicitly and make the example
safe for a zero or unusably small normalization level. Returning zero for a
zero-only retained bin would still require an example-side guard. A simple
`loose_peak > 0` guard alone does not protect against the current tiny
positive result.

### 4. P2: Basic normalization examples fail on silence

Locations:

- `distrib\docs\english\source\avisynthdoc\corefilters\audiostats.rst:159`
- `distrib\docs\english\source\avisynthdoc\corefilters\audiostats.rst:164`
- `distrib\docs\english\source\avisynthdoc\corefilters\normalize.rst:77`

For a silent track, AudioStats returns peak 0 and peak_db negative infinity.
The examples then calculate either:

```text
0.98 / 0
-1.0 - (-infinity)
```

Script floating-point division produces infinity, and the resulting
non-finite gain is rejected by Amplify or AmplifydB. The loose-peak example
also divides by zero on a completely silent track.

This differs from Normalize, which explicitly leaves silence unchanged,
despite the documentation describing the basic expressions as equivalent.

Recommended correction: guard the normalization denominator and preserve
silence, as the existing per-channel example already does:

```avs
s = AudioStats(a)
factor = s["peak"] > 0 ? 0.98 / s["peak"] : 1.0
a.Amplify(factor)
```

The dB example can similarly select a zero-dB gain for silence, using the
linear peak to decide whether normalization is applicable.

### 5. Documentation: Loose-peak example does not always clip clicks

Location:
`distrib\docs\english\source\avisynthdoc\corefilters\audiostats.rst:218`.

The example says that the loose peak sets the gain and "the clicks are
clipped." Amplify does not saturate float audio. For float input, amplified
clicks may remain above full scale; clipping occurs when subsequently
converted to an integer format.

Recommended correction: qualify the statement by output sample type, or
explicitly show integer conversion when actual clipping is intended.

## Verification

### Isolated scanner checks

Compiled a temporary C++ harness with the exact scanner and loose-peak helper
extracted from the working-tree `audio.cpp`. The harness supplied a fake clip
with controlled sample data.

Confirmed:

- Expected finite stereo peak, peak position, clipping count, sum, and
  sum-of-squares.
- Premature full-scan termination on infinity.
- The int16 Normalize/AudioStats peak discrepancy across block boundaries.
- Sparse-click loose-peak gain overflowing a float.

### Supplied AVI

Opened the file using `WavSource` with `utf8=true`:

```text
D:\Tape13\Videos\Tape 02 000321-BalázsKeresztelő_SonyHi8HMP__0029.avi
```

Built the current core in an isolated MinGW Release build and used its C API
to read the audio and call the script functions. Independently calculated
statistics with NumPy from decoded PCM samples.

| Property | Value |
|---|---:|
| Sample rate | 32,000 Hz |
| Channels | 2 |
| Format | Signed 16-bit PCM |
| Samples per channel | 4,078,070 |
| Duration | 127.4396875 s |

#### Overall results

| Measurement | AudioStats result |
|---|---:|
| Minimum | -0.908233642578125 |
| Maximum | 0.8359375 |
| Peak | 0.908233642578125 |
| Peak dBFS | -0.8360483020498939 |
| First peak sample | 2,805,317 |
| First peak time | 87.66615625 s |
| RMS | 0.15404819925668925 |
| RMS dBFS | -16.2468674798787 |
| Mean | -0.000014016307925877008 |
| Clipped samples | 0 |
| Loose peak, threshold 0.01% | 0.728515625 |
| Loose peak dBFS | -2.751222583342863 |
| Exact threshold order statistic | 0.7265625 |

The loose peak is conservatively above the exact order statistic and within
one histogram-bin width, as documented.

#### Per-channel results

The source did not provide a usable speaker mask, so AudioStats correctly
used channel names `"0"` and `"1"`.

| Measurement | Channel 0 | Channel 1 |
|---|---:|---:|
| Minimum | -0.908233642578125 | -0.880889892578125 |
| Maximum | 0.8359375 | 0.810546875 |
| Peak | 0.908233642578125 | 0.880889892578125 |
| Peak dBFS | -0.8360483020498939 | -1.1015674625013623 |
| First peak sample | 2,805,317 | 2,805,317 |
| RMS | 0.15625754459559563 | 0.1518067032295106 |
| RMS dBFS | -16.123180088044784 | -16.374181023183233 |
| Mean | -0.000013970719427901863 | -0.000014061896423852154 |
| Clipped samples | 0 | 0 |
| Loose peak, threshold 0.01% | 0.73828125 | 0.716796875 |
| Exact threshold order statistic | 0.736328125 | 0.714874267578125 |

Overall and per-channel extrema, peak positions, means, RMS values, and
clipped counts matched independent calculations. Returned dB values matched
`20 * log10(level)`. The number of samples exceeding each loose peak stayed
within the threshold allowance.

With the histogram disabled, loose_peak equaled peak, as documented.

#### Normalize comparison

Compared these expressions over the complete track:

```avs
Normalize(a, 0.98)
Amplify(a, 0.98 / AudioStats(a)["peak"])
```

| Comparison | Result |
|---|---:|
| Different output samples | 0 of 8,156,140 |
| Calculated gain | 1.0790175061321865 |
| Calculated gain dB | +0.6605698158997918 |
| Output peak, raw int16 magnitude | 32,113 |

The outputs were sample-identical for this file. This does not invalidate
the separately reproduced int16 early-stop case: this recording never
reaches the stopping threshold.

## Limitations

The real-file comparison covered this 16-bit stereo source, not a complete
matrix of all audio formats, channel layouts, or malformed/non-finite
streams. The synthetic checks covered the specific scanner edge cases
described above. No general policy for NaN input was established.

Temporary harnesses and the isolated build were removed after verification.
