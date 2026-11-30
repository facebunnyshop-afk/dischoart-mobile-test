# Live fit prototype

A separate page that tests option A from `research/realistic-try-on.md`. It is not linked from the shop, it doesn't change `boutique-photo-template.html`, and it isn't part of the GitHub Pages demo.

## What it does differently from today's overlay

| Today's overlay | Prototype |
|---|---|
| One rigid picture moved, rotated and resized | 41 × 41 mesh: torso panel plus two sleeves, bent every frame |
| Shoulders and hips only, lite model on the CPU, about 20 updates a second | Full pose model on the GPU every frame: shoulders, elbows, wrists, fingers, nose |
| Collar placed by a fixed 19 % rule | Collar placed from the shirt's own geometry, at the neck base |
| Turning squashes the whole shirt | Torso curves and the far side narrows; the shirt keeps its real length |
| Sleeves frozen in the photo's pose | Sleeves rotate toward your elbows |
| Drawn over everything | Face, hair, bare arms and forearms are drawn in front, using MediaPipe's selfie multiclass segmenter plus forearm shapes from the pose |
| Inside back collar visible | Neck opening cut away; the cut-out's red fringe neutralised |
| Fixed 57/43 smoothing (lags) | One-Euro filter: steady when still, quick when moving |
| No lighting match | Brightness follows the room light on your torso (switch it off under Test tools) |

The shirt colour and print use the same compositing code as the shop (`texture.js` copies `prepareArtwork` and `makePrintedTexture`), so print size and placement are identical. The mesh keeps the shirt's own width-to-length ratio, so the print isn't stretched; it only narrows as much as a real turn foreshortens it.

## Run it locally

From the `DischoArt` folder:

```sh
python -m http.server 8090 --bind 127.0.0.1
```

Open http://127.0.0.1:8090/prototype-live-try-on/?debug

Localhost counts as secure, so the camera works without HTTPS. `?debug` shows the mesh, the arm and neck zones, and a readout with:
- frame rate and model timings;
- camera-to-screen latency (live camera in Chrome only);
- turn angle and sleeve angles;
- print stretch compared with flat.

Add `&delegate=cpu` to force the CPU.

The first load downloads about 25 MB of models (pose 9.4 MB, segmenter 16.4 MB) from Google's model storage and jsDelivr. They are cached afterwards. Camera frames never leave the device.

Phones need HTTPS, so the page has to be published before it can be tried on Android Chrome or iPhone Safari.

## The 30-second test (one black graphic tee)

1. Choose **Charcoal** and upload one real DischoArt print with fine lines or text. Then run the same test again with **Use checkerboard test print**, which makes stretching easy to see.
2. Under **Test tools**, tap **Record 30 s test clip**. Then, in order:
   1. Stand still for 3 s at about 1.2 m.
   2. Tilt your shoulders left, then right.
   3. Turn left, then right, by about 20–30°.
   4. Step closer to about 0.6 m, then back.
   5. Cross your right forearm over the print and hold 3 s; then the left.
3. Save the clip. Load it with **Replay a clip**, and switch between the worn fit and **Compare with today's overlay** (shortcut **C**) on the same footage.
4. Do it once in a T-shirt (bare forearms) and once in long sleeves.

| Check | What to look for | Pass |
|---|---|---|
| Neckline | Cyan collar dot (debug) at your neck base; no inside back collar; no gap | Collar within about 4 % of shoulder width of your neck base |
| Sleeves | Sleeve hems stay on the upper arm when you tilt or lift your arms | No sleeve floating off the arm |
| Arm occlusion | Crossed forearm and hand drawn over the print, clean edges | Over 90 % of a bare forearm visible; note the long-sleeve result separately |
| Print distortion | Readout "width/height vs flat" (yellow box in debug) | Within ±5 % standing still; when turned, within about 6 % of the "expected from turn" value |
| Lag | Readout "camera→screen" and frame rate; watch the collar during a quick side step | Under 100 ms, at least 24 fps |

## Checked so far (30 Nov 2026)

Checked only in headless Microsoft Edge with a simulated camera and synthetic body poses and masks, at desktop size and 390 px phone size. All 21 checks pass:
- **Neck and sleeves:** the neck opening shows the person; the collar is drawn over neck skin; sleeves cover bare upper arms.
- **Fit while moving:** the collar sits at the neck base while still, tilted and close up; the shirt rotates with the shoulder line.
- **Print:** stretch is 0.5 % standing still. Turned about 30°, it narrows 14.1 %, against 14.5 % expected from real foreshortening.
- **Raised arm:** the left sleeve turns toward the raised arm.
- **Crossed forearm:** shown in front of the print. Today's overlay hides it, and also squashes the same print by about 10 %.
- **Lag:** a side step reaches 90 % in about 135–150 ms, against 220–290 ms for today's overlay. This was measured at the low frame rates of headless Edge.
- **Loading:** both models warm up during loading, so there is no multi-second freeze on the first frame. Stop releases the camera.

**Not yet verified:** a real body, real segmentation quality around arms and hair, long-sleeve occlusion, and frame rate and latency on real Android and iPhone hardware.

**Known limits:**
- It is still a 2D shirt: no side or back view.
- Turns past about 35° and arms raised overhead will look pasted on.
- Long-sleeve arms segment as clothing, so for them occlusion relies on forearm shapes from the pose.
- On iPhone the segmenter runs on the CPU, because of a reported label bug with its GPU delegate.

## Files

- `index.html`: page and controls.
- `app.js`: camera, MediaPipe pose and segmentation, frame loop, compare mode, debug view, clip record and replay.
- `garment.js`: shirt geometry measured from `assets/shirt.png`, fit tuning (`FIT`), mesh bending, today's overlay maths for the compare mode, One-Euro filter.
- `texture.js`: colour and print compositing copied from the shop, the neck cut-out and the fringe fix.
- `gl.js`: WebGL2 renderer (camera, shirt mesh with room lighting, then the pixels that belong in front of the shirt).
