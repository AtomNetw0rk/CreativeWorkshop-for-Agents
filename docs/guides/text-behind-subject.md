# Put a title behind a person

From the repository root on Windows, try this example.

```bat
bin\cw.cmd run video.effects.text-behind-subject conformance/fixtures/video/face.mp4 -o ../text-behind-demo/checked/
```

Before, a portrait moved across a plain background for 3 seconds. After, the word
TITLE stayed in the centre as the portrait crossed it. The person covered 26.6%
of the letters on average and 62.0% at most. Open `face.video.mp4` to see the
result and `face.report.json` for the measurements and warnings.

- Set `--text` to one or more lines. The included fonts cover Latin, Persian
  and Hindi. Supply `--font` for a different outline font. It must cover the whole title.
- `--size` is letter height in percent of picture height. `--color` takes hex
  like `"#FFEB60"`. Use `--position` for the centre, an edge or a corner such as
  `top-left`. Adjust `--edge_softness` in pixels around the person.
- Set `--start` and `--end` in seconds. Zero for the end means the whole
  remaining clip. Choose `none`, `fade` or `rise` for `--enter`.
- The first frame in that interval anchors the title. Pan, rotation and zoom
  can carry it off screen. Use `--follow_camera false` to hold it on screen.

Use a single shot with a visible person during the title. Damaged videos,
videos over five minutes, invalid times, empty or oversized titles and missing
letters stop the run. So do detected cuts and background motion that cannot be
tracked. A nearly unchanged plain wall counts as still. Cuts between similar
scenes, reflections, fine hair and objects at different depths can fool the
detectors. Check the result. The reported pixel error measures agreement among
tracked points, not actual drift. A null share means no fit was measured.

The MP4 keeps frame times and the first sound track. Non-AAC sound is converted
to AAC. On a local Windows CPU, a 1920 × 1080 pan with sound took 9.46 seconds
for 12 frames at 24 fps, including command startup. Longer clips may run at a
different speed.
