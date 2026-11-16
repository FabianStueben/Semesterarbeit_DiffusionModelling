"""Display-only update routing and bounded overlay caches."""
from collections import OrderedDict


def affects(reason, mode):
    # Keep legacy 'style' notifications (including saved scenes) shared.
    other = '3d' if mode == '2d' else '2d'
    return reason != 'style:' + other


def slice_array(array, plane, index):
    region = [slice(None)] * 3
    region[plane] = index
    return array[tuple(region)]


def stops_key(stops):
    return tuple((float(position), str(color)) for position, color in stops)


class OverlayCache:
    """Small LRU: never retain a cache for every slice of a patient volume."""
    def __init__(self, max_bytes=16*1024*1024, max_items=6):
        self.max_bytes, self.max_items = max_bytes, max_items
        self.values = OrderedDict()
        self.bytes = 0

    def clear(self):
        self.values.clear()
        self.bytes = 0

    def get(self, key):
        value = self.values.get(key)
        if value is not None:
            self.values.move_to_end(key)
        return value

    def put(self, key, value):
        if value.nbytes > self.max_bytes:
            return value
        previous = self.values.pop(key, None)
        if previous is not None:
            self.bytes -= previous.nbytes
        self.values[key] = value
        self.bytes += value.nbytes
        while self.bytes > self.max_bytes or len(self.values) > self.max_items:
            _, removed = self.values.popitem(last=False)
            self.bytes -= removed.nbytes
        return value
