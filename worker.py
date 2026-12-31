"""The sharper-pictures worker: protocol 1. Gets a picture, gives a larger one, one job at a time."""
import json
import os
import queue
import sys
import threading
import time
import traceback
from contextlib import nullcontext

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# Only protocol lines may reach Alcova, and libraries print: the protocol keeps stdout, and everything else gets stderr.
PROTOCOL = os.fdopen(os.dup(1), 'w', buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr
from PIL import Image, ImageChops, ImageOps, ImageStat  # noqa: E402

import seethrough  # noqa: E402
import sizes  # noqa: E402

IDLE = 60           # seconds without a job before it ends and gives the graphics card back. Alcova starts it again
NEEDS = 6 * 2**30       # the models and what they work in, on a card of 8 GB
PATIENCE = 480      # seconds to wait for room on the graphics card. Alcova ends a job after 10 minutes
MOST_OFF = 40       # how far the result may be from the picture it came from, of 255


FULL = 'The graphics card has no room: another program is using its memory. Try again when that is done'


def say(m):
    PROTOCOL.write(json.dumps(m) + '\n')
    PROTOCOL.flush()


class Cancelled(Exception):
    pass


class OutOfMemoryError(Exception):
    """No room on the card, by the name PyTorch gives it."""


def alike(made, before):
    """A black or wild result is a failure of the card, and must not reach anyone as a better picture."""
    a, b = (x.convert('RGB').resize((64, 64), Image.BOX) for x in (made, before))
    return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3 <= MOST_OFF


def room():
    """Whether the graphics card has room for the model. Other programs use it too, and may hold nearly all of it."""
    import torch
    if not torch.cuda.is_available():
        return True
    free, all_of_it = torch.cuda.mem_get_info()
    return free >= min(NEEDS, 0.85 * all_of_it)       # a smaller card gets its chance when it is empty


class Worker:
    def __init__(self, load=None, room=room, patience=PATIENCE):
        self.load = load or self.real
        self.room, self.patience = room, patience
        self.sharpener = None
        self.busy = False                     # it did something, so it may hold memory
        self.inbox = queue.Queue()
        threading.Thread(target=self.read, daemon=True).start()

    @staticmethod
    def real():
        import torch
        if torch.cuda.is_available():
            import sharpen
            return sharpen.Sharpener()
        import plain
        return plain.Sharpener()

    def read(self):
        for line in sys.stdin:
            try:
                self.inbox.put(json.loads(line))
            except ValueError:
                pass
        self.inbox.put(None)

    def run(self):
        say({'type': 'ready', 'protocol': 1})
        while True:
            try:
                m = self.inbox.get(timeout=IDLE if self.busy else None)
            except queue.Empty:
                return
            if m is None:
                return
            if m.get('type') != 'start':
                continue                      # a cancel for a job that is over
            job = m['job']
            self.busy = True
            try:
                say({'type': 'result', 'job': job, 'media': self.job(job, m.get('input') or {}, m.get('settings') or {})})
            except Cancelled:
                say({'type': 'cancelled', 'job': job})
            except Exception as e:           # noqa: BLE001: the job fails, the worker stays
                traceback.print_exc(file=sys.stderr)
                full = type(e).__name__ == 'OutOfMemoryError'
                say({'type': 'error', 'job': job, 'message': FULL if full else f'{type(e).__name__}: {e}'[:300]})
                if full:
                    return                    # what it loaded so far would stay on the card

    def step(self, job, done, note=None):
        """Progress, and the place where a cancel takes effect."""
        while not self.inbox.empty():
            m = self.inbox.get()
            if m is None:
                self.inbox.put(None)          # Alcova is gone: the loop ends on it too
                raise Cancelled
            if m.get('type') == 'cancel' and m.get('job') == job:
                raise Cancelled
        say({'type': 'progress', 'job': job, 'done': round(done, 3), **({'note': note} if note else {})})

    def job(self, job, inp, settings):
        self.step(job, 0, 'Reading the picture')
        with Image.open(inp['picture']) as f:
            before = ImageOps.exif_transpose(f)
            before.load()
            before = seethrough.honest(before)
        size = sizes.target(*before.size, min(4096, max(256, int(settings.get('longest_side', 1600)))))
        if size is None:
            return None                      # large enough already
        if self.sharpener is None:
            until = time.monotonic() + self.patience
            while not self.room():
                if time.monotonic() > until:
                    raise OutOfMemoryError
                self.step(job, 0.01, 'Waiting for room on the graphics card')
                time.sleep(2)
            self.step(job, 0.02, 'Loading the model')
            self.sharpener = self.load()
        self.step(job, 0.1, 'Making it sharper')
        import blurry
        import smallfaces
        import texture

        def far(d):
            self.step(job, 0.1 + 0.85 * d)
        solid = not before.has_transparency_data        # see-through ones are logos: they have no texture
        with self.sharpener.trained() if solid and hasattr(self.sharpener, 'trained') else nullcontext(False) as trained:
            if trained or not solid:         # the trained model needs no help: it learned from good, soft and compressed ones alike
                faces = smallfaces.find(before, size) if trained else []
                whole = 1 / (1 + .6 * len(faces))        # how much of the time the whole picture takes
                made = self.sharpener.make(before, size, lambda d: far(d * whole))
                if faces:
                    made = smallfaces.again(self.sharpener, before, made, faces, lambda d: far(whole + d * (1 - whole)))
            elif blurry.is_blurry(before):
                made = blurry.make(self.sharpener, before, size, far)
            else:
                made = texture.settle(self.sharpener.make(before, size, far), before)
        if not alike(made, before):
            raise RuntimeError("the result doesn't look like the picture")
        # Saved with next to no loss: Alcova makes the smaller ones its pages show from this. WebP at 92 took the fine grain
        # away and left a grid of 4 by 4 pixels, which showed in calm places. Only see-through ones need WebP.
        if made.mode == 'RGB':
            made.save(os.path.join(inp['out'], 'picture.jpg'), quality=98, subsampling=0, optimize=True)
            return {'file': 'picture.jpg'}
        made.save(os.path.join(inp['out'], 'picture.webp'), quality=98, method=4)
        return {'file': 'picture.webp'}


if __name__ == '__main__':
    Worker().run()
