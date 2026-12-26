# U200 demo media

[Play / download the demo](fiaccel_u200_demo.mp4).

MP4: 1920×1080, 30 fps, ~7.7 seconds (synchronized side-by-side comparison of
the exact same cropped 1080p region). Left half: uninterpolated 15 fps source
(frame-held). Right half: native 1920×1080 trained-model (`u200_int8`) U200
FPGA 2× interpolation (30 fps), executed on Alveo U200 (**38.50 dB** vs.
23.96 dB frame-hold, **+14.54 dB** over true held-out midpoints; max
3,458,710 kernel cycles, 0 over-budget frames). Normal playback (1.0×, 2 loops)
is followed by 0.5× slow motion (7.5 fps held vs. 15 fps U200 interpolated)
with live frame/midpoint indicators.

Source footage: **Big Buck Bunny**, © 2008 Blender Foundation,
[www.bigbuckbunny.org](https://www.bigbuckbunny.org/).
Licensed under [Creative Commons Attribution 3.0](https://creativecommons.org/licenses/by/3.0/).
[Original film and license](https://peach.blender.org/about/).
Changes: excerpt selection, frame interpolation, synchronized side-by-side
cropping, labels, repeated playback and slow motion. The derived demo and
preview retain the CC BY 3.0 attribution above.

[`demo_preview.gif`](demo_preview.gif) is a looping 800×450, 14 fps (0.5×
slow motion: 7 fps held vs. 14 fps U200 interpolated) synchronized side-by-side
preview for the project README. Use the MP4 for full 1080p playback.

The U200 installation photo in `docs/assets/alveo_u200.jpeg` is separate from the
film footage and appears in the [board guide](../hardware/u200/README.md).
