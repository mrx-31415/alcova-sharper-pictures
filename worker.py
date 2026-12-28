"""The sharper-pictures worker: protocol 1. Gets a picture, gives a larger one, one job at a time."""
import json
import os
import queue
import sys
import threading
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# Only protocol lines may reach Alcova, and libraries print: the protocol keeps stdout, and everything else gets stderr.
PROTOCOL = os.fdopen(os.dup(1), 'w', buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr
from PIL import Image, ImageChops, ImageOps, ImageStat  # noqa: E402

import sizes  # noqa: E402

IDLE = 60           # seconds without a job before it ends and gives the graphics card back. Alcova starts it again
MOST_OFF = 40       # how far the result may be from the picture it came from, of 255


def say(m):
    PROTOCOL.write(json.dumps(m) + '\n')
    PROTOCOL.flush()


class Cancelled(Exception):
    pass


def alike(made, before):
    """A black or wild result is a failure of the card, and must not reach anyone as a better picture."""
    a, b = (x.convert('RGB').resize((64, 64), Image.BOX) for x in (made, before))
    return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3 <= MOST_OFF


class Worker:
    def __init__(self, load=None):
        self.load = load or self.real
        self.sharpener = None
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
                m = self.inbox.get(timeout=IDLE if self.sharpener else None)
            except queue.Empty:
                return
            if m is None:
                return
            if m.get('type') != 'start':
                continue                      # a cancel for a job that is over
            job = m['job']
            try:
                say({'type': 'result', 'job': job, 'media': self.job(job, m.get('input') or {}, m.get('settings') or {})})
            except Cancelled:
                say({'type': 'cancelled', 'job': job})
            except Exception as e:           # noqa: BLE001: the job fails, the worker stays
                traceback.print_exc(file=sys.stderr)
                say({'type': 'error', 'job': job, 'message': f'{type(e).__name__}: {e}'[:300]})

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
        size = sizes.target(*before.size, min(4096, max(256, int(settings.get('longest_side', 1600)))))
        if size is None:
            return None                      # large enough already
        if self.sharpener is None:
            self.step(job, 0.02, 'Loading the model')
            self.sharpener = self.load()
        self.step(job, 0.1, 'Making it sharper')
        made = self.sharpener.make(before, size, lambda d: self.step(job, 0.1 + 0.85 * d))
        if not alike(made, before):
            raise RuntimeError("the result doesn't look like the picture")
        made.save(os.path.join(inp['out'], 'picture.webp'), quality=92, method=4)
        return {'file': 'picture.webp'}


if __name__ == '__main__':
    Worker().run()
