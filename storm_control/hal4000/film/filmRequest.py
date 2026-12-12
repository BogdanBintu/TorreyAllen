#!/usr/bin/env python
"""
The filmRequest object.

Hazen 04/17
"""

class FilmRequest(object):

    def __init__(self,
                 basename = None,
                 directory = None,
                 frames = 0,
                 overwrite = False,
                 tcp_request = False,
                 reuse_encoder_scan = False,
                 followed_by_xy_move = False,
                 **kwds):
        super().__init__(**kwds)

        assert(isinstance(frames, int))
        assert(isinstance(overwrite, bool))
        assert(isinstance(tcp_request, bool))
        assert(isinstance(reuse_encoder_scan, bool))
        assert(isinstance(followed_by_xy_move, bool))

        # The basename to use, if this is None then film.film will figure
        # out what basename to use.
        self.basename = basename

        # The directory to save the movie in. If this is none then the
        # current working directory will be used.
        self.directory = directory
        
        # Length of the film in frames. This is only relevant for TCP
        # requested movies.
        self.frames = frames

        # Whether or not to prompt the user if the filename already exists.
        self.overwrite = overwrite

        # Whether the request came from the record button of via TCP.
        self.tcp_request = tcp_request

        # Per-movie request to reuse the previous absolute encoder scan range.
        self.reuse_encoder_scan = reuse_encoder_scan
        self.followed_by_xy_move = followed_by_xy_move

    def getBasename(self):
        return self.basename

    def getDirectory(self):
        return self.directory

    def getFiletype(self):
        return self.filetype
        
    def getFrames(self):
        return self.frames

    def hasFilename(self):
        return self.filename is not None

    def isTCPRequest(self):
        return self.tcp_request

    def followedByXYMove(self):
        return self.followed_by_xy_move

    def reuseEncoderScan(self):
        return self.reuse_encoder_scan
        
    def overwriteOk(self):
        return self.overwrite
