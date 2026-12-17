# Hush After Dark — "Cozy Rainy Night in a Luxury Bedroom"

A fully procedural, code-generated ambient sleep video: a mountain-cabin bedroom at night with
floor-to-ceiling windows, heavy rain, water running down the glass, a stone fireplace, candles,
a steaming coffee mug and a sleeping cat. Picture and sound come from the Python code in `src/`;
it uses no stock footage, photos or audio samples.

## One-click render

**Windows:** double-click `RENDER_WINDOWS.bat`. It installs Python libraries into a private `.venv`,
downloads FFmpeg if you don't have it, asks for resolution (1080p or 4K) and length, then builds everything into `output/`.

**macOS / Linux:** `./render_mac_linux.sh` (needs `python3` and `ffmpeg`), e.g. `./render_mac_linux.sh --width 3840 --height 2160`.

Outputs:

| File | What it is |
|---|---|
| `output/final_2h.mp4` | The YouTube upload. It has the title card (0–5 s), the subscribe and bell animation (15–20 s), a 2-hour soundtrack that never repeats, and a 120 s picture loop joined with no visible seam |
| `output/master_loop.mp4` | The 120 s seamless master loop, with a seamless audio loop |
| `output/preview_30s.mp4` | 30-second preview / teaser |
| `output/thumbnail.jpg` | 1280×720 thumbnail |
| `output/qc_report.txt` | Loop-seam measurements, durations and loudness |

Options: `--hours 8` (any length), `--width/--height`, `--fps`, `--loop-seconds`, `--crf` (quality, lower = bigger),
`--workers` (CPU processes), `--audio-seed` (new random soundtrack), `--skip-final` (loop + preview only).

## How it works

* **`src/scene.py`** is a small 3D layout seen through a wide-angle pinhole camera. The room is made of planes and boxes:
  plank floor, wood panelling, a fieldstone chimney, a mantel, the hearth, a bed with duvet, throw and pillows,
  nightstands, lamps, a mug and candles. Every pixel stores its world position, normal, albedo and gloss. Lighting is
  computed per light: two linen-shade lamps, candles, cool moonlight through the window, and **two fire lights**.
  The scene also gets screen-space ambient occlusion, contact shadows and the cat's shadow cast by the fire.
* **`src/frames.py`** renders each frame:
  * The fire is turbulent noise scrolling upward over logs with ember cracks. Its average brightness and its
    left/right balance re-light the whole room on every frame, so the firelight moves on the walls, floor, bed and cat.
  * The varnished floor shows a blurred reflection of the fire, and the fire also reflects in the window glass.
  * Candle flames flicker and sway on their own. Steam rises from the mug, and the cat breathes slowly.
  * There is bloom, an ACES filmic tone curve, a vignette and fine grain.
* **`src/exterior.py`** draws the night sky with a moon behind cloud, two mountain ridges with mist, and three depth layers
  of pines that sway in the wind. Four rain layers fall at different depths and speeds, lit by the sky and by warm light
  spilling from the room. Sheets of rain drift across the view.
* **`src/droplets.py`** handles water on the glass:
  * About 6,000 beads refract the view behind them, upside down. They have dark rims and catch glints from the lamps and candles.
  * Sliding drops stop and start, wander sideways and grow as they absorb the beads in their path, leaving trails of
    tiny beads that later evaporate.
  * Glass that a drop has wiped slowly fills with new beads again.
* **`src/audio.py`** synthesises the sound. Rain is several bands of filtered noise plus thousands of tiny drop
  impulses and occasional taps on the glass. The fire has a low roar, crackles and soft pops, panned toward the
  fireplace on the left. Distant thunder rolls in at random every 1.5–4 minutes with slow attacks. Wind moves through
  the trees. Energy shares are 75 / 15 / 7 / 3 %. The mix sits at about -18 LUFS with a gentle limiter.
* **`src/overlay.py`** draws the title card in Cormorant Garamond and the silent subscribe, cursor and bell animation.
* **`src/build.py`** renders the loop once in parallel, encodes the intro, tail and loop parts with closed GOPs,
  stream-copies them to the requested length (no re-encoding), muxes the long soundtrack, makes the preview and
  thumbnail, and writes the QC report.

### Seamless looping
Every animated element repeats a whole number of times per 120 s loop: noise scroll speeds, wind, flicker,
breathing, rain textures, drop schedules and bead lifetimes. So frame 3600 is identical to frame 0. The QC report
checks this by comparing the last frame with the first. The 2-hour soundtrack is generated continuously and does
not loop, so you won't hear a pattern repeat.

## Customising
* Colours, light strengths and positions: the constants and `hexlin('#...')` values in `scene.py`.
* Rain heaviness: `rspecs` in `exterior.py` and the counts in `droplets.py`.
* Sound balance: `SHARES` in `audio.py`. Loudness: `level=` in `render_stream`.
* Branding text: `Overlay(title=..., subtitle=...)` in `overlay.py`.

See `LICENSES.md` for commercial-use details and `youtube/metadata.md` for the title, description and tags.
