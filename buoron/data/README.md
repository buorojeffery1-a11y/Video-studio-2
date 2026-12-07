# BUORON training data

The v0.1 trainer expects extracted frame images arranged as:

    data/
      clip_001/
        frame_0001.jpg
        frame_0002.jpg
        frame_0003.jpg
      clip_002/
        frame_0001.jpg
        frame_0002.jpg

Use only videos you own, have permission to use, or whose licence explicitly allows this training use. Do not place private videos or personal data in the public Git repository. Keep datasets outside Git and add only a small, non-sensitive manifest if needed.

For the first experiment, use short clips with clear motion, extract frames at a consistent interval, and resize in the training loader to 64x64. The first model uses the first frame as its source and later frames as targets.

This baseline learns a bounded image warp. It cannot create unseen objects, reveal hidden background, or generate complex independent object motion. Those are known limitations, not bugs to conceal.
