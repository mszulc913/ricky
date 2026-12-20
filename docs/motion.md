# Motion

ricky turns its body on its base. It turns toward the person who speaks, and it turns where you ask it to look.

Ask ricky to dance, and it dances for at most 25 s. It can also dance to celebrate big news, such as a birthday. It answers after the dance. Speak to stop the dance.

## Directions

ricky knows 8 directions, in degrees from the front of its base: 0, ±45, ±90, ±135 and 180. Positive is left. The body turns at most 160° to each side, so 180 turns it as far as it can.

The model sees the directions in each spoken message. `you_face` is where ricky faces, and `from` is where the voice came from:

```xml
<utterance id="u3" speaker="anna" you_face="0" from="90">Look at me</utterance>
```

## Turning to your voice

After 0.5 s of your speech, ricky turns toward your voice while you still talk. It also turns toward the voice that says the wake word. The body turns 45° each second.

ricky does not turn while it speaks or dances, because then its microphones hear its own voice and motors. Any voice in a conversation can turn ricky, also a TV.

## Turning on request

Ask ricky to look somewhere, for example "look at the window". The model then turns ricky to that direction, waits until the body stops, and can take a photo. Until the answer ends, your voice does not turn ricky away. After that, ricky turns to the next voice from another direction.

## Pauses

When ricky wakes or goes to sleep, it plays a routine of a few seconds. It does not turn during the routine. If the connection to the robot drops, the body stops for up to 5 s while ricky connects again.

[Motion driver](motion-driver.md) explains how the code moves the robot.
