# U200 demo media

[Play / download the demo](fiaccel_u200_demo.mp4).

MP4: 1920×1080, 180 fps, 12 seconds (vertical split comparison). Left half:
uninterpolated 90 fps source (180 frames, frame-held). Right half: native
1920×1080 trained-model U200 interpolation encoded at 180 fps (360 frames),
executed on Alveo U200 (**82.2 pairs/s**, **165.4 out fps**,
max 3,458,656 kernel cycles, 0 over-budget frames). Normal playback (4 s) is
followed by 0.25× slow motion (8 s). The source is a two-second excerpt; replay
does not add source frames.

Source footage: **Big Buck Bunny**, © 2008 Blender Foundation,
[www.bigbuckbunny.org](https://www.bigbuckbunny.org/).
Licensed under [Creative Commons Attribution 3.0](https://creativecommons.org/licenses/by/3.0/).
[Original film and license](https://peach.blender.org/about/).
Changes: excerpt selection, frame interpolation, scaling, comparison layout,
labels, repeated playback and slow motion. The derived demo and preview retain
the CC BY 3.0 attribution above.

[`demo_preview.gif`](demo_preview.gif) is a looping 960×540, 50 fps (0.28×
slow motion, 1:1 every 180 fps frame), two-second split-screen preview for the
project README. Use the MP4 for full 1080p 180 fps playback.

The U200 installation photo in `docs/assets/alveo_u200.jpeg` is separate from the
film footage and appears in the [board guide](../hardware/u200/README.md).
