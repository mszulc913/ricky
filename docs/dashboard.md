# Dashboard

On the dashboard, you can see the wait to first sound, live conversations with the photos that ricky took, the steps that failed and the fallback models that answered, recordings, what the microphones hear right now, the voices that ricky knows, memory, scheduled jobs and their runs, [backups](backups.md), machine health, and settings. The Files tab shows the files that ricky reads with its file tools, as ricky sees them. Its search box finds lines the same way as ricky's search. The button in the header turns [privacy mode](../README.md#what-ricky-does) on and off.

You can also edit ricky's memory and settings, and delete conversations, recordings and scheduled jobs. When you delete a conversation, the dashboard also deletes its photos and recordings. You cannot delete a conversation that is still going on. A changed setting applies after ricky restarts: click **Restart Ricky** on the Config tab. To change a secret or a dashboard setting, edit `settings.json` on the robot.

## Opening it

`ricky deploy` installs the dashboard on the robot. If you do not want it, set `dashboard.enabled` to false. To start it by hand, run `uv run ricky dashboard`.

Get the token with `uv run ricky remote dashboard --show-token`. Open `https://<robot-ip>:8080` from the same network, accept the self-signed certificate, and enter the token. To sign out all devices, run `uv run ricky remote dashboard --rotate-token`.

## Recordings

Use the Recordings tab to find out why ricky misheard you. It plays the newest 200 utterances that the speech-to-text model transcribed, with their transcripts.

To record, set `stt.recordings.enabled` to true. While ricky sleeps, it records only with the `transcript` wake engine. ricky keeps the recordings in `~/.local/share/ricky/recordings`, and deletes the oldest above `stt.recordings.max_megabytes`.

With the default wake engine, you can also play false wakes. A false wake is audio that the wake word model fired on, but in which the speech-to-text model heard no wake phrase.

## Voices

The Voices tab shows how well ricky [recognizes speakers](speakers.md), and lets you fix its mistakes.

Only your checks measure the share of wrong names. People mostly speak up when a name is wrong, so their corrections do not show how often ricky is right. **To check** picks 10 random named messages.

A name that you give on this tab is trusted: the voiceprints go into that person's profile at once. ricky uses each change from its next message.

A voiceprint is one sample in the profile of a person. An unknown voice is a group of similar messages that no person has yet. Click a person to list its voiceprints under the row, or click an unknown voice to list its messages. Click a name to move one of them to that person. **Nobody** puts a voiceprint back among the unknown voices. Each voiceprint shows its fit: its similarity to the rest of the profile. A low fit is probably someone else.

Your browser computes the map, which can take some seconds on a phone.
