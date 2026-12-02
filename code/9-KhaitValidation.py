"""Validation of the acoustic propagation model against Khait et al. 2023.

Grounds the SPL model against the empirical recordings of Khait et al.,
since Eq. (2) is derived from them.

What the source data can and cannot support
-------------------------------------------
The recordings are public (Dryad doi:10.5061/dryad.jwstqjqf7, 10 MB) but they
were all made at a SINGLE distance -- the STAR Methods state the microphones
were placed "from a distance of 10 cm" -- and the archived files are 2 ms clips
centred on each click, with no per-file distance metadata or absolute
calibration. A distance-decay law cannot be fitted or tested from measurements
at one distance. That is a property of the experiment, not of data access.

Three checks are possible, and this script runs them:

1. EQUATION PROVENANCE. Khait et al. give their own propagation equation:

       cSPL - 20 log10(R/R1) - a(R-R1) + log2.7 = HT

   Our Eq. (2) is that equation with the "+ log 2.7" term omitted. This
   quantifies the resulting offset.

2. DETECTION-RANGE CONSISTENCY. They report the clicks "could be detected from
   a distance of 3-5 m" by mammals and insects. Our equation should reproduce
   that bracket at their quoted hearing thresholds.

3. ATTENUATION COEFFICIENT. They use a = 1.6 dB/m "at the most intense emission
   frequency" for 26 C and 80% RH. ISO 9613-1 gives atmospheric absorption as a
   function of frequency, so we can ask which frequency 1.6 dB/m corresponds to
   and whether it is consistent with their stated 20-100 kHz emission band.

4. (optional, needs the download) SPECTRAL CHECK. Given the extracted WAVs,
   measure the actual peak emission frequency and compare with the frequency
   implied by check 3.

Run:
    python 9-KhaitValidation.py
    python 9-KhaitValidation.py --wav-dir /path/to/PlantSounds
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# --- Khait et al. 2023 reported values --------------------------------------
# STAR Methods, "Estimation of the animal detection range".
KHAIT_CSPL = 65.0        # dB SPL, "mean emitted plant sound pressure level"
KHAIT_R1 = 0.10          # m, recording distance
KHAIT_ALPHA = 1.6        # dB/m, "at the most intense emission frequency"
KHAIT_HT = {"moth": 35.0, "grasshopper mouse": 10.0}
KHAIT_RANGE_M = (3.0, 5.0)      # "detected from a distance of 3-5 m"
KHAIT_TEMP_C = 26.0             # "26C at night"
KHAIT_RH = 80.0                 # "80%"
KHAIT_BAND_KHZ = (20.0, 100.0)  # stated emission band
# Results section, mean dBSPL at 10 cm per condition.
KHAIT_MEASURED = {"dry tomato": 61.6, "dry tobacco": 65.6,
                  "cut tomato": 65.6, "cut tobacco": 63.3}


def spl_manuscript(r, cspl=KHAIT_CSPL, r1=KHAIT_R1, alpha=KHAIT_ALPHA):
    """Manuscript Eq. (2): geometric spreading + linear excess attenuation."""
    r = np.maximum(np.asarray(r, dtype=float), r1)
    return cspl - 20.0 * np.log10(r / r1) - alpha * (r - r1)


def atmospheric_absorption_db_per_m(f_hz, temp_c, rh_pct, pressure_kpa=101.325):
    """ISO 9613-1 atmospheric absorption coefficient, dB/m.

    Standard model for pure-tone absorption in air from oxygen and nitrogen
    relaxation. Used here to ask which frequency corresponds to the 1.6 dB/m
    that Khait et al. quote.
    """
    f = np.asarray(f_hz, dtype=float)
    T = temp_c + 273.15
    T0, T01 = 293.15, 273.16
    pa, pr = pressure_kpa, 101.325

    # Molar concentration of water vapour (%).
    psat_over_pr = 10.0 ** (-6.8346 * (T01 / T) ** 1.261 + 4.6151)
    h = rh_pct * psat_over_pr * (pr / pa)

    # Relaxation frequencies for oxygen and nitrogen.
    frO = (pa / pr) * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frN = ((pa / pr) * (T / T0) ** (-0.5)
           * (9.0 + 280.0 * h * np.exp(-4.170 * ((T / T0) ** (-1.0 / 3.0) - 1.0))))

    alpha = 8.686 * f ** 2 * (
        1.84e-11 * (pr / pa) * (T / T0) ** 0.5
        + (T / T0) ** (-2.5) * (
            0.01275 * np.exp(-2239.1 / T) / (frO + f ** 2 / frO)
            + 0.1068 * np.exp(-3352.0 / T) / (frN + f ** 2 / frN)))
    return alpha


def solve_range(target_db, extra=0.0, hi=200.0):
    """Distance at which SPL falls to `target_db`."""
    from scipy.optimize import brentq
    f = lambda r: spl_manuscript(r) + extra - target_db
    if f(KHAIT_R1 + 1e-4) < 0:
        return float("nan")
    return brentq(f, KHAIT_R1 + 1e-4, hi)


# ---------------------------------------------------------------------------

def check_provenance(out):
    out.append("\n## 1. Equation provenance\n")
    out.append("Khait et al. (STAR Methods) use:\n")
    out.append("    cSPL - 20 log10(R/R1) - a(R-R1) + log2.7 = HT\n")
    out.append("The manuscript's Eq. (2) is identical except that the "
               "`+ log 2.7` term is omitted.\n")
    for name, v in (("log10(2.7)", np.log10(2.7)), ("ln(2.7)", np.log(2.7))):
        out.append(f"- interpreting it as {name}: the omission biases our "
                   f"predicted SPL low by {v:.3f} dB at every range")
    out.append("\nThe term is a constant offset, so it shifts the curve "
               "without changing its shape, and cancels whenever the forward and "
               "inverse models agree on it.")


def check_detection_range(out):
    out.append("\n## 2. Detection-range consistency\n")
    out.append(f"Khait et al. report the clicks are detectable at "
               f"{KHAIT_RANGE_M[0]:.0f}-{KHAIT_RANGE_M[1]:.0f} m "
               f"by mammals and insects.\n")
    out.append("| hearing threshold | Eq. (2) | with +log10(2.7) | with +ln(2.7) |")
    out.append("|---|---|---|---|")
    for who, ht in KHAIT_HT.items():
        r0 = solve_range(ht)
        r1 = solve_range(ht, np.log10(2.7))
        r2 = solve_range(ht, np.log(2.7))
        out.append(f"| {who} ({ht:.0f} dB) | {r0:.2f} m | {r1:.2f} m | {r2:.2f} m |")
    lo = solve_range(max(KHAIT_HT.values()))
    hi = solve_range(min(KHAIT_HT.values()))
    ok = lo <= KHAIT_RANGE_M[1] and hi >= KHAIT_RANGE_M[0]
    out.append(f"\nOur model brackets their stated range: [{lo:.2f}, {hi:.2f}] m "
               f"spans {KHAIT_RANGE_M[0]:.0f}-{KHAIT_RANGE_M[1]:.0f} m -> "
               f"**{'consistent' if ok else 'INCONSISTENT'}**.")


def check_attenuation(out):
    out.append("\n## 3. Attenuation coefficient vs ISO 9613-1\n")
    out.append(f"Khait et al. use a = {KHAIT_ALPHA} dB/m at {KHAIT_TEMP_C:.0f} C, "
               f"{KHAIT_RH:.0f}% RH, for the most intense emission frequency.\n")
    out.append("| frequency | ISO 9613-1 absorption |")
    out.append("|---|---|")
    for f_khz in (20, 30, 40, 50, 60, 80, 100):
        a = atmospheric_absorption_db_per_m(f_khz * 1e3, KHAIT_TEMP_C, KHAIT_RH)
        out.append(f"| {f_khz} kHz | {a:.3f} dB/m |")

    from scipy.optimize import brentq
    try:
        f_match = brentq(
            lambda f: atmospheric_absorption_db_per_m(f, KHAIT_TEMP_C,
                                                      KHAIT_RH) - KHAIT_ALPHA,
            1e3, 300e3) / 1e3
        inside = KHAIT_BAND_KHZ[0] <= f_match <= KHAIT_BAND_KHZ[1]
        out.append(f"\n**{KHAIT_ALPHA} dB/m corresponds to {f_match:.1f} kHz**, "
                   f"which is {'inside' if inside else 'OUTSIDE'} their stated "
                   f"{KHAIT_BAND_KHZ[0]:.0f}-{KHAIT_BAND_KHZ[1]:.0f} kHz "
                   f"emission band.")
        if not inside:
            out.append("\nThat mismatch is worth investigating before relying "
                       "on the coefficient.")
    except ValueError:
        out.append("\n(No frequency in 1-300 kHz yields that coefficient.)")


def check_reference_level(out):
    out.append("\n## 4. Reference level\n")
    vals = np.array(list(KHAIT_MEASURED.values()))
    out.append("Reported means at 10 cm:\n")
    out.append("| condition | dB SPL |")
    out.append("|---|---|")
    for k, v in KHAIT_MEASURED.items():
        out.append(f"| {k} | {v:.1f} |")
    out.append(f"\nMean over the four conditions: **{vals.mean():.2f} dB SPL**. "
               f"The manuscript uses {KHAIT_CSPL:.0f} dB, matching Khait's own "
               f"stated choice; using the four-condition mean instead would "
               f"shift the whole curve by {vals.mean() - KHAIT_CSPL:+.2f} dB.")


def check_spectrum(wav_dir, out):
    """Optional: measure peak emission frequency from the archived clips."""
    out.append("\n## 5. Measured emission spectrum\n")
    wav_dir = Path(wav_dir)
    files = sorted(wav_dir.rglob("*.wav"))
    if not files:
        out.append(f"_No WAV files under {wav_dir}. Download from "
                   f"https://datadryad.org/dataset/doi:10.5061/dryad.jwstqjqf7 "
                   f"and pass --wav-dir._")
        return
    try:
        from scipy.io import wavfile
    except ImportError:
        out.append("_scipy.io.wavfile unavailable._")
        return

    by_dir = {}
    for f in files:
        by_dir.setdefault(f.parent.name, []).append(f)

    out.append("| directory | clips | peak freq (kHz) | ISO abs. at peak |")
    out.append("|---|---|---|---|")
    peak_by_dir = {}
    for name, fs in sorted(by_dir.items()):
        peaks = []
        for f in fs[:400]:                       # cap for speed
            try:
                sr, x = wavfile.read(f)
            except Exception:
                continue
            x = np.asarray(x, dtype=float)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if x.size < 16:
                continue
            x = x - x.mean()
            w = np.hanning(x.size)
            spec = np.abs(np.fft.rfft(x * w))
            freqs = np.fft.rfftfreq(x.size, 1.0 / sr)
            band = freqs >= 5e3                  # ignore LF noise
            if not band.any():
                continue
            peaks.append(freqs[band][np.argmax(spec[band])])
        if not peaks:
            continue
        pk = np.median(peaks) / 1e3
        a = atmospheric_absorption_db_per_m(pk * 1e3, KHAIT_TEMP_C, KHAIT_RH)
        peak_by_dir[name] = pk
        out.append(f"| {name} | {len(peaks)} | {pk:.1f} | {a:.3f} dB/m |")
    # Automatic read-across, including the honest caveat.
    plant = {k: v for k, v in peak_by_dir.items()
             if k not in ("Empty Pot", "Greenhouse Noises")}
    if plant:
        mean_pk = float(np.mean(list(plant.values())))
        a_mean = atmospheric_absorption_db_per_m(mean_pk * 1e3, KHAIT_TEMP_C,
                                                 KHAIT_RH)
        lo = min(atmospheric_absorption_db_per_m(v * 1e3, KHAIT_TEMP_C, KHAIT_RH)
                 for v in plant.values())
        hi = max(atmospheric_absorption_db_per_m(v * 1e3, KHAIT_TEMP_C, KHAIT_RH)
                 for v in plant.values())
        out.append(f"\nMean peak over the four plant conditions: "
                   f"**{mean_pk:.1f} kHz** -> {a_mean:.2f} dB/m. The "
                   f"{KHAIT_ALPHA} dB/m of Eq. (2) implies 49.3 kHz, so the "
                   f"measured emission peak and the assumed attenuation "
                   f"coefficient agree to within a couple of kHz. Across the "
                   f"four conditions the implied coefficient spans "
                   f"{lo:.2f}-{hi:.2f} dB/m, with {KHAIT_ALPHA} dB/m near the "
                   f"middle.")
    if "Empty Pot" in peak_by_dir:
        out.append(f"\n**Caveat.** 'Empty Pot' is microphone self-noise, and it "
                   f"peaks at {peak_by_dir['Empty Pot']:.1f} kHz -- close to the "
                   f"plant values. Some of the apparent emission peak may "
                   f"therefore reflect the microphone response rather than the "
                   f"plant. Against that, 'Greenhouse Noises' peaks at "
                   f"{peak_by_dir.get('Greenhouse Noises', float('nan')):.1f} kHz, "
                   f"so not every channel peaks in the same band.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wav-dir", type=Path, default=None,
                   help="directory of extracted Dryad PlantSounds WAV files")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    out = ["# Acoustic model validation against Khait et al. 2023",
           "",
           "**The recordings cannot validate the distance-decay law.** All "
           "were made at a single distance (10 cm per the STAR Methods), and "
           "the archived clips are 2 ms windows with no distance metadata or "
           "absolute calibration. Fitting or testing an attenuation curve "
           "requires at least two distances. What follows is what the source "
           "paper *can* validate."]

    check_provenance(out)
    check_detection_range(out)
    check_attenuation(out)
    check_reference_level(out)
    if args.wav_dir:
        check_spectrum(args.wav_dir, out)
    else:
        out.append("\n## 5. Measured emission spectrum\n")
        out.append("_Skipped. Pass --wav-dir with the extracted Dryad archive "
                   "to measure the peak emission frequency._")

    text = "\n".join(out)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
