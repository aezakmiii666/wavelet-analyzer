import numpy as np, pathlib

rng = np.random.default_rng(0)
fs, duration = 100.0, 10.0
t = np.linspace(0, duration, int(fs * duration), endpoint=False)
signal = (
    np.sin(2 * np.pi * 3 * t)
    + 0.5 * np.sin(2 * np.pi * 15 * t)
    + rng.normal(0, 0.15, len(t))
)
out = pathlib.Path(__file__).parent / "example_signal.csv"
np.savetxt(out, signal, delimiter=",", fmt="%.6f")
print(f"Сохранено: {out}  ({len(signal)} отсчётов, fs={fs} Гц)")