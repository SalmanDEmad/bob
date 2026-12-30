#!/usr/bin/env python3
"""load(cache=): a mesh takes the places of its points from a point cache (.pc2), and its look stays on it."""
import json
import os
from pathlib import Path
import runpy
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

_look = runpy.run_path(str(Path(__file__).with_name("test_default_look.py")))
BOB, pixels = _look["BOB"], _look["pixels"]
# A square of 4 points standing in the plane y = 0; the fifth lies on the first one and is joined with it.
SQUARE = [(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1), (-1, 0, -1)]
OBJ = "".join("v %g %g %g\n" % p for p in SQUARE) + "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3\nf 5/1 3/3 4/4\n"


def cache(samples, start=0, step=1):
    return (struct.pack("<12siiffi", b"POINTCACHE2\0", 1, len(samples[0]), start, step, len(samples))
            + b"".join(struct.pack("<3f", *p) for s in samples for p in s))


def shifted(x, z=0):
    return [(a + x, b, c + z) for a, b, c in SQUARE]


class Points(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "a.obj").write_text(OBJ)
        (self.dir / "a.pc2").write_bytes(cache([shifted(0), shifted(2), shifted(6, 1)], start=10, step=2))

    def bob(self, script, *args):
        run = subprocess.run([BOB, "eval", *args, "-"], input=script, cwd=self.dir, capture_output=True, text=True, timeout=60)
        return run

    def box(self, script):
        run = self.bob(script, "--json", "--full")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        a = json.loads(run.stdout)["parts"]["a"]
        return [[round(x, 5) for x in side] for side in (a["bbox_min"], a["bbox_max"])]

    def test_samples(self):
        for frame, x, z in ((0, 0, 0), (10, 0, 0), (11, 1, 0), (12, 2, 0), (13, 4, 0.5), (14, 6, 1), (99, 6, 1)):
            self.assertEqual(self.box(f'a = load("a.obj", cache="a.pc2", frame={frame})'), [[x - 1, 0, z - 1], [x + 1, 0, z + 1]], frame)
        # Where at=, rot= and the operations take it, they take it from there.
        self.assertEqual(self.box('a = load("a.obj", cache="a.pc2", frame=12, at=(0,5,0)) | move(1,0,0)'), [[2, 5, -1], [4, 5, 1]])

    def test_faces_of_many_corners(self):
        # With a corner on one of its sides a face is cut from its middle, which the cache has no point for.
        (self.dir / "n.obj").write_text("v 0 0 0\nv 1 0 0\nv 2 0 0\nv 2 0 2\nv 0 0 2\nf 1 2 3 4 5\n")
        flat = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 0, 2), (0, 0, 2)]
        (self.dir / "n.pc2").write_bytes(cache([flat, [(x, y + 3, z) for x, y, z in flat]]))
        run = self.bob('a = load("n.obj", cache="n.pc2", frame=1)', "--json", "--full")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        a = json.loads(run.stdout)["parts"]["a"]
        self.assertEqual((a["bbox_min"], a["bbox_max"], round(a["surface_area"], 5)), ([0, 3, 0], [2, 3, 2], 4))

    def test_wrong_files(self):
        (self.dir / "b.pc2").write_bytes(cache([shifted(0)[:3]]))
        (self.dir / "c.pc2").write_bytes(cache([shifted(0)])[:-4])
        for file, word in (("b.pc2", "number of points"), ("c.pc2", "cut short"), ("none.pc2", "reading none.pc2")):
            run = self.bob(f'a = load("a.obj", cache="{file}")')
            self.assertEqual(run.returncode, 1, file)
            self.assertIn(word, run.stderr, file)

    def film(self, look, still=False, more=""):
        """The pictures of three frames, seen by a camera that goes with the square, or that stands."""
        path = "" if still else "2*frame"
        script = f"""render(size=(48,48), frames=3, fps=1, spp=4, ground=false, denoise=false, bloom=0, exposure=0, tonemap="none"{more})
a = load("a.obj", cache="m.pc2") | mat({look}, roughness=1, round=0, wear=0)
world(color=(1,1,1))
camera(({path or 0},-9,0), ({path or 0},0,0), fov=10)
"""
        (self.dir / "m.pc2").write_bytes(cache([shifted(0), shifted(2), shifted(4)]))
        run = self.bob(script, "--render", "m.png")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        return [pixels(p.read_bytes()) for p in sorted(self.dir.glob("m_*.png"))]

    def test_pattern_stays_on_it(self):
        frames = self.film('"marble", scale=3')
        self.assertEqual(len(frames), 3)
        middle = [[p for row in f[12:36] for p in row[12:36]] for f in frames]
        self.assertGreater(max(p[0] for p in middle[0]) - min(p[0] for p in middle[0]), 30)
        for m in middle[1:]:
            far = [abs(a - b) for p, q in zip(middle[0], m) for a, b in zip(p, q)]
            self.assertLess(sum(far) / len(far), 6)

    def test_a_film_moves(self):
        frames = self.film("color=(0.1,0.1,0.1)", still=True)
        dark = [sum(p[0] < 128 for row in f for p in row) for f in frames]
        self.assertGreater(dark[0], 1000)
        self.assertLess(dark[2], dark[0] / 2)

    def test_shutter_blurs_between_samples(self):
        # The left edge of the square goes on by 2 in the first frame, and with it the light comes in little by little.
        grey = [sum(60 < p[0] < 220 for p in self.film("color=(0.02,0.02,0.02)", True, more)[0][24]) for more in ("", ", shutter=1")]
        self.assertLess(grey[0], 4)
        self.assertGreater(grey[1], 12)


if __name__ == "__main__":
    unittest.main()
