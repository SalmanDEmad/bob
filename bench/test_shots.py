"""shot(): a film cut from scripts and pictures, with the sounds of its shots."""
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest
import zlib

from test_sound import wav


BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")).resolve()
# A wall that gets brighter with every frame, 10 a frame.
SCENE = """level = 10
render(size=(32,24), spp=1, frames=12, fps=8, ground=false, bloom=0, exposure=0, tonemap="none", denoise=false)
world(color=(0,0,0))
camera((0,0,5), (0,0,0))
v = (frame * level + 20) / 255
wall = box(40,40,1) | mat("w", color=(0,0,0), emissive=(v,v,v), emission_strength=1)
"""


def png(w, h, value):
    row = b"\x00" + bytes([value]) * (3 * w)
    chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(row * h)) + chunk(b"IEND", b"")


class Shots(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        (self.dir / "a.pipe").write_text(SCENE)
        for k in range(10):
            (self.dir / f"p_{k:04d}.png").write_bytes(png(32, 24, 200 + k))

    def bob(self, script, *more):
        return subprocess.run([BOB, "eval", "-q", *more, "-"], input="render(size=(32,24), fps=8)\n" + script, text=True, capture_output=True, timeout=60, cwd=self.dir)

    def film(self, script, *more):
        """The brightness of each frame in its middle."""
        r = self.bob(script, *more, "--render", "f.y4m")
        self.assertEqual(r.returncode, 0, r.stderr)
        head, *frames = (self.dir / "f.y4m").read_bytes().split(b"FRAME\n")
        self.assertIn(b"W32 H24 F8:1", head)
        return [f[32 * 12 + 16] for f in frames]

    def close(self, a, b, most=2):
        self.assertEqual(len(a), len(b), a)
        self.assertLessEqual(max(abs(x - y) for x, y in zip(a, b)), most, (a, b))

    def alone(self, *more):
        r = subprocess.run([BOB, "eval", "-q", *more, "--render", "a.y4m", "a.pipe"], capture_output=True, text=True, timeout=60, cwd=self.dir)
        self.assertEqual(r.returncode, 0, r.stderr)
        return [f[32 * 12 + 16] for f in (self.dir / "a.y4m").read_bytes().split(b"FRAME\n")[1:]]

    def test_shots_follow_each_other(self):
        a = self.alone()
        b = self.alone("--set", "level=5")
        got = self.film('shot("a.pipe", frames=(2,5))\nshot("p.png", frames=(3,4))\nshot("", 2)\nshot("a.pipe", frames=3, set="level=5")\n')
        self.close(got, a[2:6] + [203, 204] + [0, 0] + b[:3])
        self.assertEqual(self.film('shot("a.pipe", frames=12)\n', "--frames", "5"), a[:5])

    def test_what_falls_does_so_as_in_the_script(self):
        (self.dir / "d.pipe").write_text(SCENE.replace("frames=12", "frames=8") + 'units("m")\nball = box(1) | mat("b", color=(0,0,0), emissive=(1,1,1)) | move(0,0,4.2)\nfloor = box(9,9,0.1) | mat("f", color=(0,0,0))\ncamera((0,-9,2), (0,0,2))\ndrop("ball")\n')
        shutil.copy(self.dir / "d.pipe", self.dir / "a.pipe")
        self.close(self.film('shot("d.pipe", frames=(1,6))\n'), self.alone()[1:7], 0)
        self.assertGreater(len(set(self.alone())), 1)

    def test_one_picture_stands_still_and_is_stretched(self):
        (self.dir / "one.png").write_bytes(png(16, 12, 90))
        self.close(self.film('shot("one.png", frames=3)\n'), [90] * 3)
        (self.dir / "b.pipe").write_text(SCENE.replace("frames=12, ", ""))
        self.close(self.film('shot("b.pipe", frames=(1,3))\n'), self.alone()[:1] * 3)

    def test_crossfade_and_fades(self):
        got = self.film('shot("p.png", frames=(0,3), fade=(0.25,0))\nshot("", 4, cross=0.25)\n')
        self.close(got, [50, 151, 202 * 0.75, 203 * 0.25, 0, 0])

    def test_pictures_that_are_there_are_not_drawn(self):
        (self.dir / "k_0001.png").write_bytes(png(32, 24, 7))
        a = self.alone()
        self.close(self.film('shot("a.pipe", frames=3, pictures="k.png")\n'), [a[0], 7, a[2]])

    def test_many_threads_give_the_same(self):
        script = 'shot("p.png", frames=10)\n' * 6 + 'shot("a.pipe", frames=12, cross=0.5)\n'
        whole = self.film(script)
        self.assertEqual(len(whole), 68)
        self.close(whole[:56], [200 + k for k in range(10)] * 5 + [200 + k for k in range(6)])

    def test_the_sound_goes_with_the_shots(self):
        (self.dir / "one.wav").write_bytes(wav([0.5] * 96000, kind="f"))
        (self.dir / "b.pipe").write_text(SCENE + 'sound("one.wav", start=0.5, gain=-20*t)\nsound(gain=-6)\n')
        r = self.bob('x = shot("p.png", frames=(4,7))\na = shot("b.pipe", frames=(2,9))\nshot("",4)\nsound("one.wav", start=x+5/fps, end=x+6/fps)\nsound("one.wav", start=a+1.375, end=a+1.5)\n', "--render", "f.wav")
        self.assertEqual(r.returncode, 0, r.stderr)
        b = (self.dir / "f.wav").read_bytes()[44:]
        x = [int.from_bytes(b[i:i + 3], "little", signed=True) / 8388607 for i in range(0, len(b), 6)]
        self.assertEqual(len(x), 16 * 6000)
        at = lambda frame: x[int(frame * 6000)]
        # Its own: in picture 5 of the first shot, which is frame 1.
        self.assertAlmostEqual(at(1.5), 0.5, 4)
        self.assertEqual((at(0.5), at(2.5)), (0, 0))
        # The one in the second shot starts at 0.5 s of that, picture 4, frame 6, and follows its time.
        self.assertEqual(at(5.5), 0)
        self.assertAlmostEqual(at(6.5), 0.5 * 10 ** (-(6 + 20 * 4.5 / 8) / 20), 2)
        # Picture 11 of it would be frame 13: there the film has a sound, though the shot is over.
        self.assertEqual(at(12.5), 0)
        self.assertAlmostEqual(at(13.5), 0.5, 4)

    def test_the_sound_fades_over_too(self):
        (self.dir / "one.wav").write_bytes(wav([0.5] * 96000, kind="f"))
        (self.dir / "b.pipe").write_text(SCENE + 'sound("one.wav")\n')
        r = self.bob('shot("b.pipe", frames=8)\nshot("", 8, cross=0.5)\n', "--render", "f.wav")
        self.assertEqual(r.returncode, 0, r.stderr)
        b = (self.dir / "f.wav").read_bytes()[44:]
        x = [int.from_bytes(b[i:i + 3], "little", signed=True) / 8388607 for i in range(0, len(b), 6)]
        self.assertEqual(len(x), 12 * 6000)
        self.assertAlmostEqual(x[2 * 6000], 0.5, 4)
        # In frame 4 an eighth of the next shot is there, in frame 6 five of them.
        self.assertAlmostEqual(x[4 * 6000], 0.5 * (7 / 8) ** 0.5, 2)
        self.assertAlmostEqual(x[6 * 6000], 0.5 * (3 / 8) ** 0.5, 2)
        self.assertEqual(x[8 * 6000], 0)

    def test_a_still_is_what_it_is_alone(self):
        (self.dir / "e.pipe").write_text('render(size=(32,24), spp=2)\nball = sphere(1) | mat("r", color=(0.8,0.2,0.1))\n')
        for out in ("s.y4m", "t.y4m"):
            r = subprocess.run([BOB, "eval", "-q", "--fps", "8", "--render", out, "e.pipe" if out == "s.y4m" else "-"], input='render(size=(32,24), fps=8)\nshot("e.pipe", frames=2)\n', text=True, capture_output=True, timeout=60, cwd=self.dir)
            self.assertEqual(r.returncode, 0, r.stderr)
        head, one = (self.dir / "s.y4m").read_bytes().split(b"FRAME\n")
        self.assertEqual((self.dir / "t.y4m").read_bytes().split(b"FRAME\n"), [head, one, one])

    def test_errors(self):
        for script, why in (
            ('shot("a.pipe")\n', "needs frames="),
            ('shot("q.png", frames=3)\n', "q_0000.png"),
            ('shot("p.png", frames=11)\n', "p_0010.png"),
            ('shot("none.pipe", frames=3)\n', "none.pipe"),
            ('shot("c.pipe", frames=3)\n', "no shots of its own"),
        ):
            (self.dir / "c.pipe").write_text('shot("a.pipe", frames=3)\n')
            r = self.bob(script, "--render", "f.y4m")
            self.assertEqual(r.returncode, 1, script)
            self.assertIn(why, r.stderr)


if __name__ == "__main__":
    unittest.main()
