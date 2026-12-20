# Backups

ricky can back up what it keeps on the robot: your conversations, its memory and scheduled jobs, the voices it knows, `settings.json` and `RICKY.md`. Each backup is one file that ricky encrypts with [age](https://age-encryption.org/). ricky keeps it on the robot, and can also upload it with [rclone](https://rclone.org/) to any storage that rclone supports, such as a cloud drive or a NAS.

## How backups work

ricky on the robot makes a backup each day at 12:00, local time. If the robot was off at that time, ricky makes the backup when it starts. ricky also makes a backup at its first start. If the robot has no conversations, memory or jobs yet, ricky does not make a backup, so that an empty robot does not replace your good backups.

ricky encrypts each backup to your public key. Only your private key can decrypt it, and the private key stays on your computer. To add the recordings, set `backup.recordings` to true. To add the camera photos, set `backup.photos` to true. Each can add about 100 MB. The voices are the voiceprints of the people that ricky knows. The voiceprints of other utterances, and the names that people gave for voices that ricky does not know yet, stay on the robot. To keep the voices off the backup, set `backup.speakers` to false.

ricky keeps the backups in `~/.local/share/ricky/backups` on the robot. A backup on the robot is lost when its SD card fails, so add a destination off the robot. ricky keeps the 3 newest backups at each destination and deletes the older ones. ricky does not touch other files at a destination.

The Backups tab of the [dashboard](dashboard.md) shows the last backup, the next one, and the backups at each destination. To make a backup at once, click **Back up now**.

`ricky deploy` makes a backup on the robot before it installs. If no destination gets that backup, the deploy stops. To deploy anyway, add `--skip-backup`. A robot with a version of ricky that cannot make backups skips this step.

## Set up backups

Install [age](https://github.com/FiloSottile/age#installation), and make a key on your computer:

```bash
age-keygen -o ~/.config/ricky/backup-key.txt
```

Keep a copy of this file in a safe place, such as a password manager. If you lose it, you cannot restore any backup.

Add the public key from the key file to `settings.json`:

```json
{
  "backup": {
    "recipients": ["age1ql3z7hjy54pw3hyww5ayyfg7zqgvc7w3j2elw8zmrj2kg5sfn9aqmcac8p"]
  }
}
```

Copy the settings to the robot:

```bash
uv run ricky deploy --copy-settings
```

ricky makes the first backup when it starts. Run `ricky config` to see the other backup settings.

To also upload the backups off the robot, add a remote for your storage to ricky's rclone config. The robot keeps the token that rclone uses to log in. Anyone who gets into the robot can use this token, so let it reach only the backup folder. For a cloud drive, rclone's own app usually reaches all your files. Make your own app or key that reaches only one folder or bucket. The [rclone page of your storage](https://rclone.org/overview/) tells how.

rclone comes with ricky. It asks for the type of storage and how to log in:

```bash
uv run rclone config --config ~/.config/ricky/rclone.conf
```

rclone says that the config file is not found until you save the first remote. Choose `n` to make a new remote. If you made your own app, give its ID as `client_id` and its secret as `client_secret`. Press Enter at the other questions that you do not know. For a cloud drive, rclone asks if it can use a web browser to log in. Answer `y`. If your browser does not open, open the link that rclone writes in the terminal. Then list the remote with the directory on the robot. A remote destination is the name of the remote, a colon, and a folder:

```json
"destinations": ["remote:ricky", "/home/pollen/.local/share/ricky/backups"]
```

Run `uv run ricky deploy --copy-settings` again, to copy the settings and `rclone.conf` to the robot.

## Restore a backup

Run the restore on your computer:

```bash
uv run ricky restore
```

The restore asks for the private key. Paste the `AGE-SECRET-KEY-…` line from the key file. The key does not show while you type, and it does not go to the robot. To read the key from the file, add `--identity ~/.config/ricky/backup-key.txt`.

The restore downloads the newest backup from the first destination and decrypts it on your computer. For a backup that is only on the robot, copy it to your computer first, and give the directory with `--from`:

```bash
mkdir -p ~/ricky-backups
scp 'pollen@reachy-mini.local:.local/share/ricky/backups/*' ~/ricky-backups/
uv run ricky restore --from ~/ricky-backups
```

The restore then stops ricky on the robot and restores the files. The robot's current files move to `~/.local/share/ricky-before-restore-<time>`. ricky does not delete them. To restore an older backup, give its name. Run `ricky restore --help` to see all options.

To set up a new robot from a backup, run `uv run ricky deploy --restore`. A backup does not hold `rclone.conf`, the wake model or a Piper voice. To copy them to the new robot, run `uv run ricky deploy --copy-settings` after the restore.

You can also decrypt a backup without ricky:

```bash
age -d -i ~/.config/ricky/backup-key.txt ricky-20261128T110000Z.tar.gz.age | tar -xzf -
```
