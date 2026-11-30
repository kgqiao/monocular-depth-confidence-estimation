"""use-confhead: Depth Anything V2 and a confidence head on a live image stream.

Modules:
    paths     where the app data is
    assets    downloads of the depth weights, the head checkpoints, and the LUT files
    luts      ImageJ and Fiji lookup tables
    model     one RGB frame -> depth and confidence
    sources   camera and video file frames
    engine    the worker that runs the model on a source and publishes frames
    server    the HTTP and WebSocket API, and the built frontend
    cli       the use-confhead command
"""
