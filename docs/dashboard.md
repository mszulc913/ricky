# Dashboard

On the dashboard, you can see the wait to first sound, conversations, recordings, the voices that ricky knows, memory, scheduled jobs and their runs, machine health, and settings.

## Opening it

`ricky deploy` installs the dashboard on the robot. If you do not want it, set `dashboard.enabled` to false. To start it by hand, run `uv run ricky dashboard`.

Get the token with `ricky dashboard --show-token`. Open `https://<robot-ip>:8080` from the same network, accept the self-signed certificate, and enter the token. To sign out all devices, run `ricky dashboard --rotate-token`.

## Recordings

Use the Recordings tab to find out why ricky misheard you. It plays the newest 200 utterances that the speech-to-text model transcribed, with their transcripts.

To record, set `stt.recordings.enabled` to true. While ricky sleeps, it records only with the `transcript` wake engine. ricky keeps the recordings in `~/.local/share/ricky/recordings`, and deletes the oldest above `stt.recordings.max_megabytes`.

With the default wake engine, you can also play false wakes. A false wake is audio that the wake word model fired on, but in which the speech-to-text model heard no wake phrase.

## Voices

The Voices tab shows how well ricky [recognizes speakers](speakers.md), and lets you fix its mistakes.

Only your checks measure the share of wrong names. People mostly speak up when a name is wrong, so their corrections do not show how often ricky is right. **to check** picks 10 random named messages.

A name that you give on this tab is trusted: the voiceprints go into that person's profile at once. ricky uses each change from its next message.

A batch is the voiceprints that went into a profile in one step. The tab marks a batch that is nearer to another person's profile than to the rest of its own, for example after two wrong answers. **undo** puts its voiceprints back among the unknown voices.

Your browser computes the map, which can take some seconds on a phone.
