"""sound(): layers of WAV files in one track beside the film."""
import math
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest


BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")).resolve()


def wav(samples, rate=48000, kind="h", channels=1, extra=b""):
    """A WAV file of `samples` from -1 to 1: kind b (8 bits), h (16), t (24), i (32), f or d (floats)."""
    size = {"b": 1, "h": 2, "t": 3, "i": 4, "f": 4, "d": 8}[kind]
    if kind in "fd":
        data = struct.pack(f"<{len(samples)}{kind}", *samples)
    elif kind == "b":
        data = bytes(round(x * 127) + 128 for x in samples)
    else:
        top = 2 ** (8 * size - 1) - 1
        data = b"".join(round(x * top).to_bytes(size, "little", signed=True) for x in samples)
    head = struct.pack("<HHIIHH", 3 if kind in "fd" else 1, channels, rate, rate * size * channels, size * channels, size * 8)
    body = b"WAVE" + extra + b"fmt " + struct.pack("<I", 16) + head + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def tone(hz, seconds, rate=48000, loud=0.5):
    return [loud * math.sin(2 * math.pi * hz * i / rate) for i in range(round(seconds * rate))]


class Sound(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def put(self, name, samples, **how):
        (self.dir / name).write_bytes(wav(samples, **how))

    def run_bob(self, script, *more, out="o.wav"):
        return subprocess.run([BOB, "eval", *more, *(["--render", out] if out else []), "-"], input=script, text=True, capture_output=True, timeout=60, cwd=self.dir)

    def mix(self, script, *more):
        """The left and the right of what the script sounds like."""
        r = self.run_bob(script, *more)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.said = r.stdout + r.stderr
        b = (self.dir / "o.wav").read_bytes()
        self.assertEqual(b[:4] + b[8:16], b"RIFFWAVEfmt ")
        self.assertEqual(struct.unpack("<IHHIIHH", b[16:36]), (16, 1, 2, 48000, 288000, 6, 24))
        self.assertEqual((b[36:40], struct.unpack("<I", b[40:44])[0], struct.unpack("<I", b[4:8])[0]), (b"data", len(b) - 44, len(b) - 8))
        x = [int.from_bytes(b[i:i + 3], "little", signed=True) / 8388607 for i in range(44, len(b), 3)]
        return x[::2], x[1::2]

    def near(self, a, b, most, start=0):
        self.assertGreaterEqual(len(a), start + len(b))
        far = max(abs(x - y) for x, y in zip(a[start:], b))
        self.assertLess(far, most)

    def test_a_layer_is_where_it_was_put(self):
        x = tone(440, 0.5)
        self.put("a.wav", x)
        left, right = self.mix('sound("a.wav", start=0.25)\n')
        self.assertEqual((len(left), left), (36000, right))
        self.assertEqual(set(left[:12000]), {0})
        self.near(left, x, 5e-5, 12000)
        # As long as the film; the frames of the film are known by the time that start= is worked out.
        left, _ = self.mix('render(frames=24, fps=24)\nsound("a.wav", start=6/fps)\n')
        self.assertEqual(len(left), 48000)
        self.near(left, x, 5e-5, 12000)

    def test_all_kinds_of_samples(self):
        x = tone(300, 0.1)
        for kind, most in (("b", 0.01), ("h", 5e-5), ("t", 1e-6), ("i", 1e-6), ("f", 1e-6), ("d", 1e-6)):
            self.put("a.wav", x, kind=kind, extra=b"LIST\x05\x00\x00\x00abcde\x00")
            self.near(self.mix('sound("a.wav")')[0], x, most)
        two = [y for a in x for y in (a, -a / 2)]
        self.put("a.wav", two, channels=2)
        left, right = self.mix('sound("a.wav")')
        self.near(left, x, 5e-5)
        self.near(right, [-a / 2 for a in x], 5e-5)

    def test_other_rates(self):
        for rate in (8000, 22050, 44100, 96000, 44056):
            self.put("a.wav", tone(1000, 0.3, rate), rate=rate, kind="f")
            left, _ = self.mix('sound("a.wav")')
            self.assertEqual(len(left), 14400)
            self.near(left[2000:], tone(1000, 0.3)[2000:12000], 1e-3)
        # What 48000 samples cannot hold is not heard as something else.
        self.put("a.wav", tone(35000, 0.3, 96000), rate=96000, kind="f")
        self.assertLess(max(map(abs, self.mix('sound("a.wav")')[0][2000:12000])), 5e-3)

    def test_pieces_fades_gain_pan(self):
        self.put("a.wav", [0.5] * 48000, kind="f")
        left, right = self.mix('sound("a.wav", from=0.25, to=0.75, gain=-6, fade=(0.1,0.2), pan=0.5)')
        g = 10 ** (-6 / 20) * 0.5
        self.assertEqual(len(right), 24000)
        self.near(right, [g * min(1, i / 4800, (24000 - i) / 9600) for i in range(24000)], 1e-4)
        self.near(left, [x / 2 for x in right], 1e-6)
        # end= is in the film, and what is cut there does not click.
        left, _ = self.mix('sound("a.wav", start=0.5, end=0.75, peak=-20)')
        self.assertEqual(len(left), 36000)
        self.near(left, [0.1] * 11700, 1e-4, 24000)
        self.assertLess(abs(left[-1]), 1e-3)
        # A start before the film leaves out what comes before it; a list starts it again and again.
        left, _ = self.mix('sound("a.wav", start=-0.5)')
        self.assertEqual(len(left), 24000)
        left, _ = self.mix('sound("a.wav", start=[0, 0.5], gain=-12)')
        self.assertAlmostEqual(left[30000], 2 * left[10000], 5)

    def test_volume_follows_the_time(self):
        self.put("a.wav", [0.5] * 96000, kind="f")
        left, right = self.mix('render(frames=20, fps=10)\nsound("a.wav", gain=keys(t,[(0,0),(1,-20)],"linear"), pan=keys(t,[(0,-1),(1,1)],"linear"))')
        self.assertAlmostEqual(left[10], 0.5, 3)
        self.assertAlmostEqual(right[10], 0, 3)
        self.assertAlmostEqual(right[90000], 0.05, 4)
        self.assertAlmostEqual(left[90000], 0, 4)
        # The whole mix, by a sound() without a file.
        left, _ = self.mix('render(frames=20, fps=10)\nsound("a.wav")\nsound(gain=-20*t)\n')
        self.assertAlmostEqual(left[48000], 0.05, 4)

    def test_loops_have_no_seam(self):
        self.put("a.wav", [0.5] * 48000, kind="f")
        left, _ = self.mix('render(frames=100, fps=10)\nsound("a.wav", loop=0.25)')
        self.assertEqual(len(left), 480000)
        # Where two copies of the same overlap it is louder, never quieter.
        self.assertTrue(all(0.499 < x < 0.72 for x in left[:-300]))
        self.put("a.wav", tone(100, 0.5), kind="f")
        left, _ = self.mix('sound("a.wav", loop=0.001, end=3)\nsound("a.wav", start=2.9, gain=-90)')
        # Each round is shorter by what the ends overlap.
        self.near(left[48000 - 48 * 2 + 500:], tone(100, 0.5)[500:20000], 1e-3)

    def test_ducking(self):
        self.put("bed.wav", [0.1] * 48000 * 4, kind="f")
        self.put("voice.wav", tone(200, 1), kind="f")
        bed = 'render(frames=40, fps=10)\nsound("bed.wav", under="voice", duck=12)\n'
        left, right = self.mix(bed + 'sound("voice.wav", start=1, name="voice")\n')
        voice = tone(200, 1)
        self.assertAlmostEqual(left[40000], 0.1, 4)
        self.assertAlmostEqual(left[48000 + 40000] - voice[40000], 0.1 * 10 ** (-12 / 20), 3)
        self.assertAlmostEqual(left[-1000], 0.1, 2)
        self.mix(bed)
        self.assertIn('no sound has that name=', self.said)

    def test_in_space(self):
        self.put("a.wav", tone(500, 0.5), kind="f")
        rms = lambda x: math.sqrt(sum(y * y for y in x) / len(x))
        cam = "camera((0,-1,0), (0,5,0))\n"
        left, right = self.mix(cam + 'sound("a.wav", at=(0,3,0))')
        # In front: the same at both ears, at a quarter of the loudness from 4 times as far.
        self.assertEqual(left, right)
        self.assertAlmostEqual(rms(left), rms(tone(500, 0.5)) / 4, 2)
        far = self.mix(cam + 'sound("a.wav", at=(0,7,0))')[0]
        self.assertAlmostEqual(rms(far) / rms(left), 0.5, 1)
        # To the right: later, quieter and duller at the left; and the other way round for a camera that looks back.
        left, right = self.mix(cam + 'sound("a.wav", at=(9,-1,0), near=0)')
        self.assertGreater(rms(right), 1.8 * rms(left))
        first = lambda x: next(i for i, y in enumerate(x) if abs(y) > 0.002)
        self.assertTrue(20 <= first(left) - first(right) <= 28)
        back = self.mix('camera((0,-1,0), (0,-5,0))\nsound("a.wav", at=(9,-1,0), near=0)')
        self.assertEqual((left, right), (back[1], back[0]))
        # In millimetres it is as far.
        same = self.mix('units("mm")\ncamera((0,-1000,0), (0,5000,0))\nsound("a.wav", at=(9000,-1000,0), near=0)')
        self.near(same[0], left, 1e-6)
        # It passes from left to right, and so does one that stays where it is if the camera turns.
        for line in ("camera((0,0,0),(0,1,0))\nsound('a.wav', loop=0.1, at=(4*t-4,1,0))", "camera((0,0,0),(1-t,1,0))\nsound('a.wav', loop=0.1, at=(0,2,0))"):
            left, right = self.mix("render(frames=48, fps=24)\n" + line)
            self.assertGreater(rms(left[:9600]), 1.2 * rms(right[:9600]))
            self.assertGreater(rms(right[-9600:]), 1.2 * rms(left[-9600:]))
        r = self.run_bob('sound("a.wav", at=(0,3,0))')
        self.assertIn("camera", r.stderr)

    def test_too_loud_is_told(self):
        self.put("a.wav", tone(100, 0.2, loud=1.0), kind="f")
        left, _ = self.mix('sound("a.wav", gain=3)\n')
        self.assertEqual(max(left), 1)
        self.assertIn("3.0 dB too loud", self.said)
        self.mix('sound("a.wav", gain=3)\nsound(gain=-3)\n')
        self.assertNotIn("too loud", self.said)

    def test_only_what_the_sound_needs_runs(self):
        self.put("a.wav", tone(100, 0.1))
        script = """def hit(at) = sound("a.wav", start=at)
a = load("not_there.obj")
when = 0.5
more = [hit(when * i) for i in range(3)]
"""
        self.assertEqual(len(self.mix(script)[0]), 48000 + 4800)
        self.assertNotEqual(self.run_bob(script, out="o.png").returncode, 0)

    def test_same_bytes_and_beside_a_film(self):
        self.put("a.wav", tone(441, 0.5, 44100), rate=44100)
        script = 'a = box(1) | rot(0,0,90*t)\nrender(size=(32,24), spp=1, frames=4, fps=8)\nsound("a.wav", loop=true, pan=sin(t))\n'
        self.mix(script)
        one = (self.dir / "o.wav").read_bytes()
        r = self.run_bob(script, "--render", "f.y4m", "--render", "f.png")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.dir / "o.wav").read_bytes(), one)
        self.assertEqual((self.dir / "f.y4m").read_bytes().count(b"FRAME\n"), 4)
        self.assertEqual(len(list(self.dir.glob("f_*.png"))), 4)
        self.assertEqual(len(list(self.dir.glob("o*"))), 1)
        r = self.run_bob(script, out="f.y4m")
        self.assertIn("--render f.wav", r.stdout + r.stderr)

    def test_errors(self):
        self.put("a.wav", tone(100, 0.1))
        (self.dir / "b.wav").write_bytes(b"ID3 no wave")
        for script, why in (
            ("a = box(1)\n", "no sound("),
            ('sound("c.wav")\n', "c.wav"),
            ('sound("b.wav")\n', "not a WAV file"),
            ('sound("a.wav", from=0.2)\n', "nothing is left"),
            ('sound("a.wav", start=1e30)\nrender(frames=2)\n', None),
            ('sound("a.wav", start="now")\n', "start"),
            ('sound("a.wav", volume=2)\n', "unknown keyword 'volume'"),
            ('render(frames=3)\nsound("a.wav", start=t)\n', "may follow the time"),
        ):
            r = self.run_bob(script)
            self.assertEqual(r.returncode, int(why is not None), script)
            self.assertIn(why or "", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
