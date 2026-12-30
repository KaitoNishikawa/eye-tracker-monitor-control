# Gaze monitor prototype

Works out which monitor you're looking at from a webcam, and moves the mouse cursor there.

## Run

```
./run.sh        # start the app
./run.sh test   # run the tests (no webcam needed)
```

- **Windows:** run it from WSL. It uses Windows Python 3.12, with its packages in
  `%LOCALAPPDATA%\gaze-monitor`.
- **macOS:** copy this folder to the Mac and run it there. It needs Python 3.12 as `python3`. macOS asks
  for camera access for your terminal; if the video doesn't start, allow it and run again. macOS is untested.

## Use

1. The first time it sees a setup, it covers your monitors and shows dots in four passes. Allow about two
   minutes with two monitors. Press Space to start each pass, or Esc to cancel.
   - **Look naturally:** look at each dot however you like.
   - **Eyes only:** point your head at the large ring, then follow the nearby dots with your eyes.
   - **Turn your head:** keep your eyes on the dot while arrows tell you which way to turn.
   - **Lean around:** keep your eyes on the dot while you lean back, lean in and shift sideways.

   A dot turns green and starts recording once your gaze has moved the right way and settled. Dots you
   didn't reach, or that don't fit with the rest, come back at the end of the pass.
2. The live view then puts a green "Looking here" label on the monitor it thinks you're looking at.
   If you turn so far that the webcam loses your face, it picks the outermost monitor on that side.
3. **Accuracy test** shows new dots and scores natural looking, eyes only, leaning back and leaning in
   separately.

Recalibrate if you move the webcam or a monitor.

## Cursor following

Off every time the app starts. Turn it on or off with the button or **Ctrl+Alt+G**. On Windows the
shortcut works in every app, on macOS only while this window is active.

- The cursor goes back to where you last left it on that monitor, or to the middle the first time. A
  checkbox makes it always use the middle. A green ring shows where it landed.
- It waits until there has been no typing, clicking, scrolling or mouse movement for 0.5 seconds, and
  never moves while a mouse button is held.
- It moves once each time you look at another monitor. If you take the cursor elsewhere, it stays there.
- Only the cursor moves. The window you're typing in keeps the keyboard.

If you move the cursor straight back within 3 seconds, the jump is counted as a probable mistake. The
timings are at the top of `cursor.py`, and how long your gaze must hold is in `Switcher` in `model.py`.

## Setups

A setup is the set of monitors, how they're arranged, and the webcam. Each one has its own calibration,
which loads automatically when you plug it in. If there's more than one possible webcam, the app asks
once and remembers the answer for those monitors.

## Privacy

Video is processed on this computer and never saved. `data/` holds only numbers (head angles, eye
positions), your monitors' models and serial numbers, webcam names, test scores, a setting, and the
time and direction of each cursor jump. To avoid interrupting you, the app asks the system how long ago
the last input was. It never sees which keys you press.

## Code

- `tracker.py`: webcam to face and eye measurements
- `model.py`: measurements to monitor, plus the rule for when to switch
- `dots.py`: calibration and test dots
- `fixation.py`: deciding when you've arrived at a dot, and spotting dots that don't fit
- `layout.py`: where the monitors sit relative to each other, in cm
- `setups.py`: recognising setups and saving calibrations
- `cursor.py`: moving the cursor, when not to, and the shortcut
- `app.py`: windows and overall flow
