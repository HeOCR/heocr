"""A zip writer for the Office fixtures whose bytes do not depend on the clock.

``ZipFile.writestr`` with a plain name stamps each member with the current time (2-second steps), so the same
fixture built twice could differ in its bytes, and with it a record's input sha256."""

from __future__ import annotations

import zipfile

STAMP = (1980, 1, 1, 0, 0, 0)


class FixedZip(zipfile.ZipFile):
    def writestr(self, zinfo_or_arcname, data, compress_type=None, compresslevel=None):
        if isinstance(zinfo_or_arcname, str):
            zinfo_or_arcname = zipfile.ZipInfo(zinfo_or_arcname, date_time=STAMP)
            zinfo_or_arcname.compress_type = self.compression
            zinfo_or_arcname.external_attr = 0o600 << 16
        super().writestr(zinfo_or_arcname, data, compress_type, compresslevel)
