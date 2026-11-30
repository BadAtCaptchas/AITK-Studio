"""Compact records for Studio's ordinary, uncached still-image datasets."""
from types import SimpleNamespace

import numpy as np


CROP_FIELDS = ("scale_to_width", "scale_to_height", "crop_x", "crop_y", "crop_width", "crop_height")


class LazyImageFileList:
    def __init__(self, paths, dimensions, item_kwargs, config):
        self._paths = b"\0".join(path.encode("utf-8", "surrogateescape") for path in paths)
        self._offsets = np.empty(len(paths) + 1, dtype=np.int64)
        self._offsets[0] = 0
        for i, path in enumerate(paths, 1):
            self._offsets[i] = self._offsets[i - 1] + len(path.encode("utf-8", "surrogateescape")) + 1
        self._dimensions = np.asarray(dimensions, dtype=np.int32).reshape(-1, 2)
        self._item_kwargs = item_kwargs
        self._config = config
        self._geometry = None

    def __len__(self):
        return len(self._dimensions) * (1 << (int(bool(self._config.flip_x)) + int(bool(self._config.flip_y))))

    def _position(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return index

    def _path(self, base):
        start, end = self._offsets[base:base + 2]
        return self._paths[start:end - 1].decode("utf-8", "surrogateescape")

    def iter_paths(self):
        for index in range(len(self)):
            yield self._path(index % len(self._dimensions))

    def _fields(self, index):
        n = len(self._dimensions)
        base = index % n
        flip_group = index // n
        flip_x = bool(self._config.flip_x and flip_group & 1)
        flip_y = bool(self._config.flip_y and flip_group >= (2 if self._config.flip_x else 1))
        width, height = map(int, self._dimensions[base])
        return base, width, height, flip_x, flip_y

    def geometry(self, index):
        if self._geometry is not None:
            return dict(zip(CROP_FIELDS, map(int, self._geometry[index])))
        _, width, height, _, _ = self._fields(index)
        w, h = int(width * self._config.scale), int(height * self._config.scale)
        return dict(zip(CROP_FIELDS, (w, h, 0, 0, w, h)))

    def set_geometry(self, index, values):
        if self._geometry is None:
            geometry = [tuple(self.geometry(i).values()) for i in range(len(self))]
            self._geometry = np.asarray(geometry, dtype=np.int64).reshape(-1, len(CROP_FIELDS))
        for key, value in values.items():
            self._geometry[index, CROP_FIELDS.index(key)] = value

    def bucket_items(self):
        self._geometry = np.zeros((len(self), len(CROP_FIELDS)), dtype=np.int64)
        for index in range(len(self)):
            base, w, h, flip_x, flip_y = self._fields(index)
            item = SimpleNamespace(
                path=self._path(base) if self._config.random_crop else None,
                width=w, height=h, flip_x=flip_x, flip_y=flip_y, dataset_config=self._config,
                has_point_of_interest=False, is_audio_model=False, num_frames=1,
            )
            yield item
            self._geometry[index] = tuple(getattr(item, key) for key in CROP_FIELDS)

    def __getitem__(self, index):
        from toolkit.data_transfer_object.data_loader import FileItemDTO

        index = self._position(index)
        base, w, h, flip_x, flip_y = self._fields(index)
        item = FileItemDTO(path=self._path(base), plain_image_size=(w, h),
                           **self._item_kwargs, **self.geometry(index))
        item.flip_x, item.flip_y = flip_x, flip_y
        return item

    def __iter__(self):
        return (self[i] for i in range(len(self)))
