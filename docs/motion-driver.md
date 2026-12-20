# Motion driver

The motion driver moves the Reachy Mini: the head, the antennas and the body yaw. `ReachyMotionDevice` in `ricky/robot/reachy/motion.py` is the driver. `ConsoleMotionDevice` takes its place when ricky runs on a computer without a robot. It only logs.

## One thread owns the robot

The asyncio code never calls the robot. It gives work to one worker thread, and only that thread talks to the robot daemon:

```mermaid
flowchart LR
    callers[conversation, voice input, tools] -- commands --> queue[command queue]
    callers -- newest voice direction --> slot[voice slot]
    queue --> worker[worker thread]
    slot --> worker
    worker -- set_target 30 times a second --> daemon[robot daemon]
```

The worker waits for a command until the next tick. A tick happens 30 times a second. When a command arrives, the worker runs it. When no command arrives, it ticks.

Most commands only change state, and the next tick moves the robot. Wake and sleep are different: they run the SDK routines `wake_up` and `goto_sleep`, which take a few seconds. No tick runs during a routine. After it, the tick clock skips that time, so the animation does not jump.

Each command is a span in the trace of the code that sent it. A failed command reports `MotionCommandFailed`. A failed tick reports `MotionAnimationFailed` one time, and the driver logs when the ticks recover. A failed tick also stops the dance, and fails a waiting rotation or dance with `MotorsNotRespondingError`.

## A tick

`Animation` in `ricky/robot/reachy/animation.py` holds the state, and its `tick` gives the next target. One tick does these steps:

1. Take the newest voice direction from the slot, and turn toward it if `Animation.follow` accepts it.
2. Move the antenna sway toward the amplitude of the current activity, and step the breath of the head.
3. Step the body yaw toward its target, at 45° a second.
4. Make the head pose in the body frame: from a recorded move if one plays, or from the animation.
5. Turn that pose by the body yaw, so the head points where the body points. Send it with `set_target`.
6. If a rotation waits and the body stands still, resolve its future. If a dance waits and its last step has blended out, resolve its future.

While ricky speaks and the body stands still, the tick sends no head pose. The daemon then moves the head with the voice.

## Activities

Code that wants to show what ricky does takes an activity lease. The lease starts the activity, and the last release stops it:

```python
with motion.switch(Activity.THINKING) as thinking:
    thinking.on()
```

The conversation holds `ACKNOWLEDGING` for each answer, the motion renderer turns `THINKING` on while the model thinks, and the speech renderer holds `SPEAKING`. The activity sets the antenna sway: calm, faster while ricky acknowledges, fastest while it thinks.

## Directions

The body faces one of 8 directions in the base frame: 0, ±45, ±90, ±135 and 180, with positive to the left. `ricky/robot/direction.py` turns DoA readings into a direction, and a direction into a body yaw within ±160°. [Motion](motion.md) tells what the user sees.

The voice input calls `follow_voice(direction)` on each speech frame after 0.5 s of speech. The call only writes the slot, so it never fills the command queue. `Animation.follow` refuses the direction while ricky speaks, while a dance plays, or while the facing is held.

## Rotations

A tool awaits a rotation. The command carries a `concurrent.futures.Future`, and the tick resolves it:

```python
rotation = await motion.rotate(90)  # Rotation(start=0, end=90), after the body stops
```

A rotation sets the facing hold. The conversation wraps each answer in `motion.facing_hold()`, and the hold ends with the answer. A new rotation, sleep or close fails the waiting future with `RotationInterruptedError`. A rotation while ricky sleeps fails with `RobotAsleepError`.

## Dances

A dance is a list of steps. A step is a recorded move: a move of Pollen's dances library, or one of 10 moves of its emotions library, such as `dance2` or `laughing1`. The `dance` tool awaits the dance:

```python
await motion.dance(["groovy_sway_and_roll", "yeah_nod"])  # after the last step has blended out
```

`MovePlayer` in `ricky/robot/reachy/moves.py` plays the steps. `Animation` samples the player at each tick, so a dance never stops the worker. Each step blends in from the last pose sent in 0.3 s. After the last step, the head blends back to the animation in 0.5 s. A step faces the front of the body, so it turns along with the body.

A new dance, sleep or close fails the waiting future with `DanceInterruptedError`. When the await is cancelled, for example when someone talks over ricky, the current step blends out and the next steps are dropped. The sound of a step plays to its end, because the SDK cannot stop one sound alone.
