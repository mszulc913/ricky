# Speakers

ricky recognizes who speaks each message from the voice. It learns a voice when a person says who they are, such as "it's Anna". The model then knows who asks, so it can answer Anna and Tom differently.

A name from the voice is a guess. ricky never uses it to allow or refuse an action.

## How ricky names a voice

ricky makes a voiceprint from the first 4 s of speech in each message. A voiceprint is a vector of 192 numbers. A model on the robot makes it, and the voiceprint does not leave the robot.

ricky compares the voiceprint with the profile of each person that it knows. A profile is the mean of the 50 newest voiceprints of one person. If a profile is near enough, the message gets that person's id, such as `bob`.

If no profile is near enough, the voiceprint goes into the pool. The pool holds the voices that ricky does not know, from all conversations. ricky puts near voiceprints in the pool into one group, which is probably one person. A message from a group of 3 or more voiceprints gets a number, such as `unknown-2`. A message from a smaller group gets `unknown-new`.

The model sees each spoken message with its name, such as `<utterance id="u3" speaker="bob">hey</utterance>`.

## How ricky learns a voice

ricky learns only from what people say. A message that matches a profile does not change that profile.

When `unknown-2` speaks, the model asks one time in the conversation who is speaking. When a person says who they are, the model gives the name to ricky. One answer is enough if the voice is already near that person's profile. In other cases, ricky needs 2 answers with the same name for the group. After the first answer, the model asks to confirm:

> **Anna:** It's Anna.
>
> **ricky:** Anna, right?
>
> **Anna:** Yes.

When the group has 3 or more voiceprints and 2 answers, its voiceprints go into Anna's profile. If Anna has no profile, ricky makes one. If the group is smaller, ricky keeps the answers until Anna speaks more.

If ricky uses a wrong name, say who you are, such as "no, I'm Jake". ricky takes back only the voiceprints that went into a profile with that message. They go back into the pool, and the right name counts as a new answer.

## What ricky keeps and sends

ricky keeps the voices in `~/.local/share/ricky/speakers.db` on the robot:

- The profiles keep the 50 newest voiceprints of each person.
- The pool keeps the voiceprints of unknown voices for 30 days, up to 1000. It also keeps the names that people gave for them.
- ricky keeps the voiceprint and transcript of the last 1000 messages that matched a profile.

To forget all voices, stop ricky and delete `speakers.db`. When ricky uses another speaker model, it deletes all voices, because the old voiceprints do not fit the new model.

The model gets the names and ids of the people that ricky knows, and the name of each spoken message. These go to OpenRouter with the rest of the conversation. The traces on the robot keep the name and the score of each message. They also go to your [telemetry](telemetry.md) endpoints, if you set them.

A [backup](backups.md) holds the profiles. The pool, the names given for unknown voices, and the voiceprints of single messages stay on the robot.

To turn off speaker recognition, set `speakers.enabled` to false.
