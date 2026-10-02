"""Standalone diagnostic scripts, run with ``python -m tools.<name>``.

This file is what makes ``tools`` a *regular* package. Without it the directory
is only a namespace-package portion, and Python's import machinery prefers a
regular package found later on ``sys.path`` over an earlier namespace portion —
so an unrelated ``tools`` package inside a container image (the NGC PyTorch
images ship one) would shadow this directory entirely.
"""
