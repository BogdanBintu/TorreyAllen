"""Set napari's reader preferences so drag-and-drop never asks which reader:

* any XXX.zarr folder -> napari-zarr-channels: opens XXX_cN.zarr channel sets
                         and old-format XXX.zarr; hands other .zarr to napari
* every other folder   -> napari's built-in reader (same as before)

napari adds a trailing slash to folder paths before matching. The leading
"*?/" makes napari treat the channel patterns as more specific than "*/".
Existing preferences you set yourself for other patterns are kept.
"""
from napari.settings import get_settings

CHANNEL_PATTERNS = ["*?/*_c[0-9].zarr/", "*?/*_c[0-9][0-9].zarr/", "*?/*.zarr/"]

settings = get_settings()
prefs = dict(settings.plugins.extension2reader)
for pattern in CHANNEL_PATTERNS:
    prefs[pattern] = "napari-zarr-channels"
prefs.setdefault("*/", "napari")
settings.plugins.extension2reader = prefs
settings.save()

print("napari reader preferences:")
for pattern, reader in prefs.items():
    print(f"  {pattern:28s} -> {reader}")
print("Saved to", settings.config_path)
