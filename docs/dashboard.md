# Dashboard

On the dashboard, you can see the wait to first sound, conversations with the photos that ricky took, the steps that failed and the fallback models that answered, recordings, the voices that ricky knows, memory, scheduled jobs and their runs, machine health, and settings.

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

Click a person or an unknown voice to list its voices under the row, and click a name to move one voice to that person. **nobody** puts a voice back among the unknown voices. For a person, each voice shows its fit: its similarity to the rest of the profile. A low fit is probably someone else.

Your browser computes the map, which can take some seconds on a phone.

## Errors

When a step of a turn fails, the Conversations tab shows it under the message, with the error. A step is speech-to-text, the chat model, a tool, or text-to-speech. A yellow **fallback** line shows that the next model in your settings answered, for example `deepseek/deepseek-v4.1-flash → openai/gpt-5.6-luna`. A red **error** line shows a failure that no other model replaced, such as a tool error or a failure of the last model in the list.

The session list marks each session that has a fallback. The charts on the Vitals tab count the turns of the current session that fell back. The errors table on the Vitals tab lists each failed step of the last 14 days, with a link to its session.
