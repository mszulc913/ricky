# Speakers

ricky recognizes who speaks each message from the voice. It learns a voice when a person says who they are, such as "it's Anna". The model then knows who asks, so it can answer Anna and Tom differently.

A name from the voice is a guess. ricky never uses it to allow or refuse an action.

## How ricky names a voice

ricky makes a voiceprint from the first 4 s of speech in each message. A voiceprint is a vector of 192 numbers. A model on the robot makes it, and the voiceprint does not leave the robot.

ricky compares the voiceprint with the profile of each person that it knows. A profile is the mean of the 50 newest voiceprints of one person. If a profile is near enough, the message gets that person's id, such as `bob`.

If no profile is near enough, the voiceprint goes into the pool. The pool holds the voices that ricky does not know, from all conversations. ricky puts near voiceprints in the pool into one group, which is probably one person. A message from a group of 3 or more voiceprints gets a number, such as `unknown-2`. A message from a smaller group gets `unknown-new`.

```mermaid
flowchart TD
    heard[ricky hears a message] --> near{Is the voiceprint near a profile?}
    near -- yes --> known[The id of that person, such as bob]
    known --> learn{Is it very near, and has the profile learned fewer than 3 messages in this conversation?}
    learn -- yes --> learned[The voiceprint goes into the profile]
    learn -- no --> kept[The profile does not change]
    near -- no --> pool[The voiceprint joins a group in the pool]
    pool --> size{Has the group 3 or more voiceprints?}
    size -- yes --> numbered[unknown-2]
    size -- no --> new[unknown-new]
```

The model sees each spoken message with its name, such as `<utterance id="u3" speaker="bob" you_face="0" from="45">hey</utterance>`. [Motion](motion.md) explains `you_face` and `from`.

An unknown voice also shows the nearest profile and its similarity, such as `<utterance id="u4" speaker="unknown-2" closest="bob 0.34" you_face="0" from="0">hi</utterance>`. A similarity below 0.40 does not give a name. The model does not ask who `unknown-new` is. It takes the closest person as likely, but not certain.

## How ricky learns a voice

ricky learns a new voice only from what people say. After that, a profile also grows from the messages that match it.

When a message is very near a profile, its voiceprint goes into that profile. Each profile learns at most 3 messages in one conversation, so it keeps voiceprints from many conversations, rooms and moods. A message that is only just near enough gets the name, but does not change the profile. Thus a guest who sounds a little like you does not slowly move your profile toward their voice.

When `unknown-2` speaks, the model asks one time in the conversation who is speaking. When a person says who they are, the model gives the name to ricky. If that person has a profile, all voiceprints of the group go into it at once. For a new name, ricky needs 2 answers with that name for the group. ricky saves the first answer, and the model does not ask again in that conversation. The second answer usually comes in a later conversation, when the model asks again:

> **unknown-2:** Turn off the lights.
>
> **ricky:** Who is speaking?
>
> **Anna:** It's Anna.

When the group has 3 or more voiceprints and 2 answers, ricky makes a profile for Anna from them. If the group is smaller, ricky keeps the answers until Anna speaks more. A new person thus gets a profile in the second conversation, not in the first.

If ricky uses a wrong name, say who you are, such as "no, I'm Jake". ricky takes back only the voiceprints that went into a profile with that message. They go back into the pool, and the right name counts as a new answer.

```mermaid
flowchart TD
    answer[A person says who spoke a message] --> name{What name did ricky give the message?}
    name -- the same person --> unchanged[Nothing changes]
    name -- another person --> back[ricky puts the voiceprint back into the pool]
    name -- unknown --> close
    back --> close{Does that person have a profile?}
    close -- yes --> added[The group goes into the profile]
    close -- no --> saved[ricky saves the answer on the group]
    saved --> enough{Has the group 3 or more voiceprints and 2 answers with one name?}
    enough -- yes --> profile[ricky makes a profile from the group]
    enough -- no --> wait[The answers wait for more speech or a second answer]
```

## What ricky keeps and sends

ricky keeps the voices in `speakers.db` in the `storage.root` directory (default `~/.local/share/ricky`) on the robot:

- The profiles keep the 50 newest voiceprints of each person.
- The pool keeps the voiceprints of the 1000 newest messages from unknown voices, and the names that people gave for them. A quiet month does not delete them.
- ricky keeps the voiceprint, transcript and score of the last 1000 messages that matched a profile.

To correct a name, to take a wrong batch of voiceprints out of a profile, or to forget one person, use the Voices tab of the [dashboard](dashboard.md). To forget all voices, stop ricky and delete `speakers.db`. When ricky uses another speaker model, it deletes all voices, because the old voiceprints do not fit the new model.

The model gets the names and ids of the people that ricky knows, and the name of each spoken message. These go to OpenRouter with the rest of the conversation. The traces on the robot keep the name and the score of each message. They also go to your [telemetry](telemetry.md) endpoints, if you set them.

A [backup](backups.md) holds the profiles. The pool, the names given for unknown voices, and the voiceprints of single messages stay on the robot.

To turn off speaker recognition, set `speakers.enabled` to false.
