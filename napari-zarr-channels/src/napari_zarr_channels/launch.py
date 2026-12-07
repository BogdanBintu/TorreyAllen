"""Start napari with the extra 'Mosaic' menu.  Run:  python -m napari_zarr_channels.launch"""
import sys


def main():
    import napari

    from ._mosaic_gui import add_mosaic_menu

    viewer = napari.Viewer()
    add_mosaic_menu(viewer)
    if len(sys.argv) > 1:  # files given on the command line, like `napari file.zarr`
        viewer.open(sys.argv[1:], plugin=None)
    napari.run()


if __name__ == "__main__":
    main()
