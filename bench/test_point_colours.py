#!/usr/bin/env python3
"""Colours of the points of an OBJ (v x y z r g b): between the corners, times color=, kept by joins and loading."""
from pathlib import Path
import runpy
import tempfile
import unittest

_look = runpy.run_path(str(Path(__file__).with_name("test_default_look.py")))
run, pixels = _look["run"], _look["pixels"]
# A red square beside a green one, whose points are where red ones are, over a white one without colours and one
# from black to white. The first face has no area: loading drops it, and the colours stay with those that remain.
OBJ = """v -1 0 0 1 0 0
v 0 0 0 1 0 0
v 0 0 1 1 0 0
v -1 0 1 1 0 0
v 0 0 0 0 1 0
v 1 0 0 0 1 0
v 1 0 1 0 1 0
v 0 0 1 0 1 0
v -1 0 -1
v 0 0 -1
v 0 0 0
v -1 0 0
v 0 0 -1 0 0 0
v 1 0 -1 1 1 1
v 1 0 0 1 1 1
v 0 0 0 0 0 0
f 1 2 2
f 1 2 3
f 1 3 4
f 5 6 7 8
f 9 10 11 12
f 13 14 15
f 13 15 16
"""
VIEW = """
camera((0,-9,0), (0,0,0), fov=12.68)
world(color=(1,1,1))
render(size=(40,40), spp=16, ground=false, denoise=false, exposure=0, bloom=0, tonemap="none")
"""


class PointColours(unittest.TestCase):
    def look(self, script):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.obj"
            path.write_text(OBJ)
            rows = pixels(run(script.replace("FILE", str(path)) + VIEW, "a.png"))
        # In linear light.
        return lambda x, y: [(c / 255 / 12.92 if c < 11 else ((c / 255 + 0.055) / 1.055) ** 2.4) for c in rows[y][x]]

    def test_colours(self):
        flat = " | mat(color=%s, roughness=1, round=0, wear=0)"
        for script in ("a = load('FILE')" + flat % "(1,1,1)",
                       "a = join([load('FILE') | move(0,5,0), box(0.1, at=(0,9,0))]) | move(0,-5,0)" + flat % "(1,1,1)"):
            at = self.look(script.replace("'", '"'))
            red, green, white = at(10, 10), at(30, 10), at(10, 30)
            # What it mirrors is white and the same everywhere: 4 % at most.
            self.assertGreater(red[0], 0.8)
            self.assertLess(max(red[1:]), 0.06)
            self.assertGreater(green[1], 0.8)
            self.assertLess(max(green[0], green[2]), 0.06)
            self.assertGreater(min(white), 0.8)
            # Up to the edge where two colours meet in one place, and even between the corners.
            self.assertLess(at(18, 10)[1], 0.06)
            self.assertLess(at(21, 10)[0], 0.06)
            for x in (24, 30, 36):
                self.assertAlmostEqual(at(x, 30)[1], (x + 0.5 - 20) / 20 * 0.96 + 0.02, delta=0.06)

    def test_times_color(self):
        a, b = (self.look('a = load("FILE") | mat(color=%s, roughness=1, round=0, wear=0, metallic=1)' % c) for c in ("(1,1,1)", "(0.5,0.5,0.5)"))
        self.assertAlmostEqual(b(10, 10)[0] / a(10, 10)[0], b(10, 30)[0] / a(10, 30)[0], delta=0.03)


if __name__ == "__main__":
    unittest.main()
