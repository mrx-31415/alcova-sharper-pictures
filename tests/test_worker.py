"""The protocol and the sizes, with a stand-in for the model."""
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import sizes  # noqa: E402


@pytest.mark.parametrize('w,h,want', [(266, 328, (1064, 1312)), (400, 600, (1066, 1600)), (1600, 900, (1600, 900)), (1400, 900, (1600, 1028)), (2001, 1333, (2002, 1334)), (3000, 2000, None), (100, 100, (400, 400))])
def test_sizes(w, h, want):
    assert sizes.target(w, h, 1600) == want


FAKE = '''
import sys; sys.path.insert(0, {root!r})
import worker
from PIL import Image
class S:
    def make(self, im, size, step):
        {wait}
        step(.5); return Image.new('RGB', size) if {black} else im.resize(size)
rooms = iter({rooms})
worker.Worker(S, room=lambda: next(rooms, True), patience={patience}).run()
'''


def ask(tmp_path, size, then=None, black=False, rooms=(), patience=60, notes=None):
    """Starts one job and gives its last answer. Input stays open while it works, as Alcova keeps it."""
    pic = tmp_path / 'in.png'
    Image.new('RGB', size, (200, 180, 160)).save(pic)
    code = FAKE.format(root=str(ROOT), black=black, rooms=list(rooms), patience=patience, wait='import time; time.sleep(.3)' if then else 'pass')
    p = subprocess.Popen([sys.executable, '-c', code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    for m in [{'type': 'start', 'job': '1', 'input': {'picture': str(pic), 'out': str(tmp_path)}, 'settings': {}}, *([then] if then else [])]:
        p.stdin.write(json.dumps(m) + '\n')
    p.stdin.flush()
    assert json.loads(p.stdout.readline()) == {'type': 'ready', 'protocol': 1}
    while (m := json.loads(p.stdout.readline()))['type'] == 'progress':
        assert 0 <= m['done'] <= 1
        if notes is not None:
            notes.append(m.get('note'))
    p.communicate(timeout=10)
    assert p.returncode == 0
    return m


def test_makes_a_larger_one(tmp_path):
    assert ask(tmp_path, (100, 150)) == {'type': 'result', 'job': '1', 'media': {'file': 'picture.jpg'}}
    assert Image.open(tmp_path / 'picture.jpg').size == (400, 600)


def test_leaves_a_large_one(tmp_path):
    assert ask(tmp_path, (3000, 1000))['media'] is None


def test_a_black_result_is_an_error(tmp_path):
    assert ask(tmp_path, (100, 100), black=True)['type'] == 'error'
    assert not (tmp_path / 'picture.jpg').exists()


def test_cancel(tmp_path):
    assert ask(tmp_path, (100, 100), then={'type': 'cancel', 'job': '1'})['type'] == 'cancelled'


def test_waits_for_room_on_the_card(tmp_path):
    notes = []
    assert ask(tmp_path, (100, 100), rooms=[False], notes=notes)['type'] == 'result'
    assert 'Waiting for room on the graphics card' in notes


def test_says_plainly_that_the_card_is_full(tmp_path):
    assert ask(tmp_path, (100, 100), rooms=[False] * 9, patience=-1)['message'].startswith('The graphics card has no room')


def test_texture_comes_back_only_where_it_was_lost():
    np = pytest.importorskip('numpy')
    import texture
    grain = np.random.default_rng(1).normal(128, 12, (400, 300)).clip(0, 255).astype(np.uint8)
    before, smooth = Image.fromarray(grain).convert('RGB'), Image.new('RGB', (300, 400), (128, 128, 128))
    rough = lambda im: float(np.asarray(im.convert('L'), float).std())
    assert rough(texture.settle(smooth, before, .85)) > .7 * rough(before)
    assert abs(rough(texture.settle(before, before, .85)) - rough(before)) < .5       # nothing lost, nothing added
    wave = lambda much: Image.fromarray(np.tile(128 + much * np.sin(np.arange(300) / 5), (400, 1)).astype(np.uint8)).convert('RGB')
    assert rough(texture.settle(wave(60), wave(30), .85)) < 1.25 * rough(wave(30))       # drawn twice as hard, and set right
    assert rough(texture.settle(smooth.resize((900, 1200)), before)) < 2     # enlarged a lot: it has none at this scale


def scene(soft):
    """Made-up picture with detail of all sizes, as a photo has, and the same one out of focus."""
    import numpy as np
    import texture
    a = sum(texture.blur(np.random.default_rng(s).normal(0, 1, (400, 600)).astype('float32'), 2 ** s) * 2 ** s for s in range(6))
    a = texture.blur(a, soft)
    return Image.fromarray((128 + 40 * a / a.std()).clip(0, 255).astype('uint8')).convert('RGB')


def test_tells_a_blurry_one_from_a_good_one():
    import blurry
    assert not blurry.is_blurry(scene(0))
    assert blurry.is_blurry(scene(3))
    assert not blurry.is_blurry(scene(3).resize((150, 100)))        # small is something else


def test_bands_go_and_edges_stay():
    import blurry
    import numpy as np
    slope = np.tile(np.linspace(60, 120, 600, dtype=np.float32), (100, 1))
    a = np.stack([np.round(slope / 4) * 4, slope * 0 + 90, np.round(slope / 5) * 5], -1)
    a[:, 400:] += 60
    b = blurry.without_bands(a.copy())
    steps = [np.abs(np.diff(x[50, 40:360], axis=0)).max() for x in (a, b)]
    assert steps[0] >= 4 and steps[1] < 2
    assert abs((b[50, 403] - b[50, 396]).mean() - (a[50, 403] - a[50, 396]).mean()) < 6


@pytest.mark.parametrize('draws,times', [(True, 2), (False, 1)])
def test_a_blurry_one_is_drawn_from_two_starts(draws, times):
    import blurry
    import numpy as np
    seen, done = [], []

    class Model:
        def make(self, im, size, step):
            seen.append(im.size)
            step(1)
            return im.resize(size)
    Model.draws = draws
    im = scene(3)
    made = blurry.make(Model(), im, (1200, 800), done.append)
    assert made.size == (1200, 800) and len(seen) == times and done == sorted(done) and done[-1] <= 1
    assert np.abs(np.asarray(made.resize(im.size), float) - np.asarray(im, float)).mean() < 4
    assert made.tobytes() == blurry.make(Model(), im, (1200, 800), done.append).tobytes()


@pytest.mark.parametrize('soft', [0, 3])
@pytest.mark.parametrize('there', [True, False])
@pytest.mark.parametrize('solid', [True, False])
def test_the_trained_model_draws_every_solid_picture_by_itself(tmp_path, monkeypatch, soft, there, solid):
    import blurry
    import texture
    import worker
    from contextlib import contextmanager
    on, made, helped = [], [], []

    class Model:
        draws = True

        @contextmanager
        def trained(self):
            on.append(1)
            yield there
            on.pop()

        def make(self, im, size, step=lambda d: None):
            made.append(bool(on))
            return im.resize(size)
    settle, make = texture.settle, blurry.make
    monkeypatch.setattr(texture, 'settle', lambda *a: helped.append('settle') or settle(*a))
    monkeypatch.setattr(blurry, 'make', lambda *a: helped.append('blurry') or make(*a))
    im = scene(soft)
    if not solid:
        im.putalpha(Image.linear_gradient('L').resize(im.size))
    im.save(tmp_path / 'in.png')
    w = worker.Worker.__new__(worker.Worker)
    w.sharpener, w.step = Model(), lambda *a: None
    assert w.job('1', {'picture': str(tmp_path / 'in.png'), 'out': str(tmp_path)}, {})['file'].startswith('picture.') and not on
    if there or not solid:
        assert made == [solid] and not helped       # in one go, and nothing measured or put back
    else:
        assert helped == (['blurry'] if soft else ['settle'])      # as before, when the file isn't there


@pytest.mark.parametrize('least,solid', [(255, True), (252, True), (90, False)])
def test_a_layer_in_which_nothing_is_see_through_changes_nothing(tmp_path, least, solid):
    import worker
    from contextlib import contextmanager
    on, seen = [], []

    class Model:
        @contextmanager
        def trained(self):
            on.append(1)
            yield True

        def make(self, im, size, step=lambda d: None):
            seen.append(im.mode)
            return im.resize(size)
    im = scene(0)
    layer = Image.new('L', im.size, 255)
    layer.paste(least, (0, 0, 50, 50))
    im.putalpha(layer)
    im.save(tmp_path / 'in.png')
    w = worker.Worker.__new__(worker.Worker)
    w.sharpener, w.step = Model(), lambda *a: None
    made = w.job('1', {'picture': str(tmp_path / 'in.png'), 'out': str(tmp_path)}, {})['file']
    assert (bool(on), seen, made) == ((True, ['RGB'], 'picture.jpg') if solid else (False, ['RGBA'], 'picture.webp'))


def test_a_small_face_is_made_again_and_the_rest_stays(tmp_path, monkeypatch):
    import numpy as np
    import smallfaces
    import worker
    from contextlib import contextmanager
    made, done = [], []

    class Model:
        @contextmanager
        def trained(self):
            yield True

        def make(self, im, size, step=lambda d: None):
            made.append(size)
            step(1)
            return im.resize(size) if len(made) == 1 else Image.new('RGB', size, (250, 0, 0))
    scene(0).save(tmp_path / 'in.png')         # 600 x 400, and becomes 1600 x 1066
    monkeypatch.setattr(smallfaces, 'find', lambda im, size: [[700, 500, 50, 60]])
    w = worker.Worker.__new__(worker.Worker)
    w.sharpener, w.step = Model(), lambda job, d, note=None: done.append(d)
    f = w.job('1', {'picture': str(tmp_path / 'in.png'), 'out': str(tmp_path)}, {})['file']
    a = np.asarray(Image.open(tmp_path / f)).astype(int)
    red = (a[..., 0] - a[..., 1]) > 200
    assert made[1:] == [(1024, 1024)] and red[530, 725]                # the face is new
    y, x = np.nonzero((a[..., 0] - a[..., 1]) > 12)
    assert 570 <= x.min() < x.max() <= 880 and 375 <= y.min() < y.max() <= 685            # and only what is around it
    assert done == sorted(done) and done[-1] <= 1


@pytest.mark.parametrize('face', [[0, 0, 30, 40], [1550, 860, 50, 60], [800, 400, 70, 90]])
def test_the_part_around_a_face_stays_inside(face):
    import smallfaces
    x, y, side = smallfaces.place(face, (1600, 900))
    assert x >= 0 and y >= 0 and x + side <= 1600 and y + side <= 900 and side >= 192
    assert smallfaces.fade(side)[0].max() == 0 and smallfaces.fade(side)[side // 2, side // 2] == 1


def test_only_faces_of_the_right_size_are_found(tmp_path, monkeypatch):
    import sys
    import types
    import numpy as np
    import smallfaces
    assert smallfaces.find(scene(0), (1600, 1066)) == []               # without the finder there are none
    (tmp_path / 'finder').write_bytes(b'')
    monkeypatch.setattr(smallfaces, 'FINDER', str(tmp_path / 'finder'))
    rows = np.zeros((4, 15), np.float32)
    rows[:, 2] = [10, 32, 48, 200]          # as wide as they are at 1280: 12, 40, 60 and 250 in the result
    finder = types.SimpleNamespace(detect=lambda a: (4, rows))
    monkeypatch.setitem(sys.modules, 'cv2', types.SimpleNamespace(FaceDetectorYN=types.SimpleNamespace(create=lambda *a: finder)))
    assert [round(f[2]) for f in smallfaces.find(scene(0), (1600, 1066))] == [60, 40]


def test_one_so_blurry_that_only_compression_is_left_counts_too():
    import blurry
    import numpy as np
    dice = np.random.default_rng(3)
    # As in a photo, the finer the detail, the less there is of it.
    f = np.hypot(np.fft.fftfreq(640)[:, None], np.fft.rfftfreq(960)[None])
    y = np.fft.irfft2(np.fft.rfft2(dice.normal(0, 1, (640, 960))) / np.maximum(f, .002) ** 1.4, (640, 960))
    sharp = Image.fromarray((128 + 40 * y / y.std()).clip(0, 255).astype(np.uint8)).convert('RGB')
    f = io.BytesIO()
    sharp.filter(ImageFilter.GaussianBlur(2.6)).save(f, 'JPEG', quality=40)
    gone = Image.open(f).convert('RGB')
    assert blurry.falls(gone) >= blurry.FALLS       # by its finest detail alone it would pass for a sharp one
    assert blurry.is_blurry(gone)
    assert not blurry.is_blurry(sharp)
