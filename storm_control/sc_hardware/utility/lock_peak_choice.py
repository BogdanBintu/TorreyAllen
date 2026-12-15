#!/usr/bin/env python
"""
Choose which spot to fit in one half of a camera focus-lock image.

Some setups show a second, reflected spot next to the real one. With
spots = 2 the two brightest spots are compared. If their brightness is
comparable (the brighter is at most brightness_ratio times the dimmer)
the lower one in the image (larger row) is used, otherwise the brighter.
"""
import numpy


def checkSpotChoice(spots, brightness_ratio):
    """Return (spots, brightness_ratio) checked, or raise ValueError."""
    if isinstance(spots, bool) or spots not in (1, 2):
        raise ValueError("spots_per_side must be 1 or 2, not {!r}.".format(spots))
    try:
        brightness_ratio = float(brightness_ratio)
    except (TypeError, ValueError):
        raise ValueError("spot_brightness_ratio must be a number, not {!r}.".format(brightness_ratio))
    if not (brightness_ratio >= 1.0 and numpy.isfinite(brightness_ratio)):
        raise ValueError("spot_brightness_ratio must be 1.0 or more, not {!r}.".format(brightness_ratio))
    return int(spots), brightness_ratio


def choosePeak(rows, heights, spots = 1, brightness_ratio = 1.5, baseline = 0.0):
    """
    Return the index of the peak to fit.

    rows - Row of each peak in the image (a larger row is lower in the image).
    heights - Brightness of each peak, e.g. its height in the smoothed image.
    spots - 1 to always use the brightest peak, 2 to compare the two brightest.
    brightness_ratio - The two brightest peaks are comparable if the brighter
                       is at most this many times as bright as the dimmer.
    baseline - Background level included in heights. It is subtracted
               before the brightness comparison.
    """
    heights = numpy.asarray(heights, dtype = float)
    order = numpy.argsort(-heights, kind = "stable")
    brightest = int(order[0])
    if (spots < 2) or (order.size < 2):
        return brightest

    second = int(order[1])
    bright = heights[brightest] - baseline
    dim = heights[second] - baseline
    if (dim > 0.0) and (bright <= brightness_ratio * dim):
        return brightest if (rows[brightest] >= rows[second]) else second
    return brightest
