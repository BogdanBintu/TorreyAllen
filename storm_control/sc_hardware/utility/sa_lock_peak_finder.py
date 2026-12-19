#!/usr/bin/env python
"""
Peak finder for use by the camera based focus locks. This 
version requires the storm-analysis project.

Hazen 11/17
"""
import numpy
import tifffile

import storm_analysis.sa_library.dao_fit_c as daoFitC
import storm_analysis.sa_library.fitting as fitting
import storm_analysis.sa_library.ia_utilities_c as iaUtilsC
import storm_analysis.sa_library.matched_filter_c as matchedFilterC

import storm_analysis.simulator.draw_gaussians_c as dg

import storm_control.sc_hardware.utility.lock_peak_choice as lockPeakChoice


class LockPeakFinder(object):
    """
    spots = 1 fits the brightest peak. spots = 2 compares the two brightest
    peaks and fits the lower one if their brightness is within
    brightness_ratio of each other (see lock_peak_choice).

    margin is how close to the image edges (in pixels) a peak may be.
    The default is the fit window size, 4 sigma. It can be as small as
    half the fit window (2 sigma), so the window stays inside the image.
    """
    def __init__(self, offset = None, sigma = None, threshold = None, spots = 1, brightness_ratio = 1.5,
                 margin = None, **kwds):
        super().__init__(**kwds)

        [self.spots, self.brightness_ratio] = lockPeakChoice.checkSpotChoice(spots, brightness_ratio)
        self.margin = margin
        self.mfit = None
        self.mxf = None
        self.offset = offset
        self.roi_size = int(4.0 * sigma)
        self.sigma = sigma
        self.threshold = threshold + offset

        # Filter for smoothing the image for peak finding.
        #
        self.fg_filter = None

    def cleanup(self):
        if self.mfit is not None:
            self.mfit.cleanup(verbose = False)
            #self.fg_filter.cleanup()

    def findFitPeak(self, image):
        """
        Returns the 2D gaussian fit to the brightest peak in the image,
        or to the chosen one of the two brightest peaks (see spots).
        """
        # Convert image and add offset, this is to keep the MLE fitter from
        # overfitting the background and/or taking logs of zero.
        #
        image = numpy.ascontiguousarray(image, dtype = numpy.float64)
        image += self.offset
        
        # Create the peak fitter object, if we have not already done this.
        #
        if self.mfit is None:
            # MaximaFinder adds one pixel to the margin at each edge.
            # For a narrow crop, leave room for the centered fit window.
            # A chosen margin is never less than half the fit window.
            half_window = (self.roi_size + 1) // 2
            margin = self.roi_size if self.margin is None else max(int(round(self.margin)), half_window)
            if min(image.shape) <= 2 * (margin + 1):
                margin = half_window
            self.mxf = iaUtilsC.MaximaFinder(margin = margin,
                                            radius = 2 * self.sigma,
                                            threshold = self.threshold,
                                            z_values = [0.0])
            background = numpy.zeros(image.shape)

            # Create convolution filter.
            fg_psf = fitting.gaussianPSF(image.shape, self.sigma)
            self.fg_filter = matchedFilterC.MatchedFilter(fg_psf)

            # Create fitter.
            self.mfit = daoFitC.MultiFitter2DFixed(roi_size = self.roi_size)
            #self.mfit = daoFitC.MultiFitter2D()
            #self.mfit = daoFitC.MultiFitter3D()
            #self.mfit.default_tol = 1.0e-3
            self.mfit.initializeC(image)
            self.mfit.newImage(image)
            self.mfit.newBackground(background)
        else:
            self.mfit.newImage(image)

        # Find peaks.
        self.mxf.resetTaken()
        smoothed_image = self.fg_filter.convolve(image)
        [x, y, z, h] = self.mxf.findMaxima([smoothed_image], want_height = True)

        # No peaks found check
        if(x.size == 0):
            return [0, 0, False]

        # Background level for comparing two spots. The smoothed image
        # varies slowly, so every 4th pixel is enough (and much faster).
        baseline = numpy.median(smoothed_image[::4, ::4]) if (self.spots > 1 and x.size > 1) else 0.0
        max_index = lockPeakChoice.choosePeak(y, h,
                                              spots = self.spots,
                                              brightness_ratio = self.brightness_ratio,
                                              baseline = baseline)

        peaks = {"x" : numpy.array([x[max_index]]),
                 "y" : numpy.array([y[max_index]]),
                 "z" : numpy.array([z[max_index]]),
                 "sigma" : numpy.array([self.sigma])}

        # Pass peaks to fitter & fit.
        self.mfit.newPeaks(peaks, "finder")
        self.mfit.doFit(max_iterations = 50)

        # Check for fit convergence.
        if (self.mfit.getUnconverged() == 0):
            # Return peak location.
            x = self.mfit.getPeakProperty("x")
            y = self.mfit.getPeakProperty("y")
            return [y[0], x[0], True]
        else:
            return [0, 0, False]

