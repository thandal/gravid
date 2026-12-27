# Orbital coverage and detection for PSR J1400−1431

[Article](../../../articles/orbital-bank-sensitivity/article.md) ·
[Reproduction guide and file map](../../../articles/orbital-bank-sensitivity/README.md)

Run `python replay.py` here to check the four tables using NumPy and SciPy.
`conditional.py` compares the best-fit template with the free and
constrained banks at three false-alarm probabilities. `detection.py`
checks the first two by direct simulation. `draw_losses.py` evaluates
the noiseless losses with full TEMPO2 delays. The simulations hold
frequency and spin-down fixed. They use no gravitational-wave strain.

The fitted orbit, covariance and offsets are shared with
[the O4ab analysis](../o4ab_targets/). Keep the directory layout intact
when running the scripts.
