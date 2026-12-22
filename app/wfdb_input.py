"""Read self-contained, multiplexed WFDB pairs without following header paths."""

import re

import numpy as np


def read_pair(header, payload, supplied_name, lead):
    try:
        lines = [line for line in header.decode("ascii").splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
        record, count, rate, size = lines[0].split()[:4]
        n, fs, size = int(count), int(rate), int(size)
    except (UnicodeError, IndexError, ValueError) as exc:
        raise ValueError("The WFDB header needs a single record, channel count, integer rate and sample count.") from exc
    if "/" in record or not 1 <= n <= 12 or not 100 <= fs <= 1000 or not 5 * fs <= size <= 300 * fs:
        raise ValueError("Use a single WFDB record with 1–12 channels, 100–1000 Hz, and 5 seconds to 5 minutes.")
    channels = [line.split() for line in lines[1:n+1]]
    if len(channels) != n or any(len(channel) < 9 for channel in channels):
        raise ValueError("Every WFDB channel needs a complete signal specification.")
    encoding = channels[0][1]
    if encoding not in {"16", "212"} or any(c[1] != encoding or c[0] != supplied_name for c in channels):
        raise ValueError("Use one matching .dat file with multiplexed WFDB format 16 or 212 and no offsets.")
    leads = [" ".join(channel[8:]) for channel in channels]
    if lead.strip().upper() not in {"II", "MLII", "LEAD II"}:
        raise ValueError("Select an explicitly labelled II or MLII lead.")
    choices = [i for i, name in enumerate(leads) if name.upper() == lead.strip().upper()]
    if len(choices) != 1:
        raise ValueError("The requested lead must occur exactly once in the WFDB header.")
    channel = channels[choices[0]]
    gain_field = re.fullmatch(r"(\d+(?:\.\d+)?)(?:\((-?\d+)\))?(?:/(mV|uV|V))?", channel[2])
    if not gain_field or float(gain_field[1]) <= 0:
        raise ValueError("The selected lead needs a valid ADC gain and voltage units.")
    gain, explicit_baseline, unit = gain_field.groups()
    try:
        baseline = int(explicit_baseline if explicit_baseline is not None else channel[4])
    except ValueError as exc:
        raise ValueError("The selected lead has an invalid baseline.") from exc
    if encoding == "16":
        if len(payload) != n * size * 2:
            raise ValueError("The signal file length does not match the WFDB header.")
        signal = np.frombuffer(payload, dtype="<i2")
        missing = -32768
    else:
        if len(payload) != ((n * size + 1) // 2) * 3:
            raise ValueError("The signal file length does not match the WFDB header.")
        code = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3).astype(np.int16)
        signal = np.empty(len(code)*2, dtype=np.int16)
        signal[::2] = code[:, 0] | ((code[:, 1] & 15) << 8)
        signal[1::2] = code[:, 2] | ((code[:, 1] & 240) << 4)
        signal[signal >= 2048] -= 4096
        missing = -2048
    selected = signal[:n*size].reshape(size, n)[:, choices[0]]
    if np.any(selected == missing):
        raise ValueError("The selected channel contains WFDB missing-value markers.")
    scale = {"mV": 1.0, "uV": .001, "V": 1000}[unit or "mV"]
    return (selected.astype(float) - baseline) * scale / float(gain), fs
