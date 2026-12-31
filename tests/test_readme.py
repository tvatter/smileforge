"""The code of the README runs, in its order, and does what it says there."""

import re

import numpy as np
import pytest

from experiments import REPO


def test_the_code_of_the_readme(capsys):
  text = (REPO / "README.md").read_text(encoding="utf-8")
  own, quotes, splines, cvi = re.findall(r"```python\n(.*?)```", text, re.S)
  names = {}
  exec(own, names)
  assert capsys.readouterr().out.startswith("1\n")
  exec(quotes, names)
  assert names["r"].within_error == 1
  fit = names["r"].surface
  exec(splines, names)
  assert names["r"].repairs > 0
  T, k, iv, error = np.transpose(names["quotes"])
  for s in (fit, names["r"].surface):
    at = [float(s.iv(*x)) for x in zip(T, k)]
    assert (abs(at - iv) < error).all()
  pytest.importorskip("clarabel")
  exec(cvi, names)
  assert names["r"].iv_rmse < 5e-4
