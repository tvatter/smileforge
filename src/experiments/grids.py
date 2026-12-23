"""Named fixed knot grids of the draft method, as used in the benchmark and
on the replay fixtures (their parameters are on G8). fit's default instead
builds a grid from the quotes (smileforge.coverage_grid)."""

G5 = (-1.25, -0.5, 0.0, 0.5, 1.25)
G7 = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
G8 = (-3.5, -2.25, -1.25, -0.5, 0.0, 0.5, 1.25, 2.25)
W10 = (-6.0, -3.5, -2.25, -1.25, -0.5, 0.0, 0.5, 1.25, 2.25, 3.5)
GRIDS = {"G5": G5, "G7": G7, "G8": G8, "W10": W10}
