# Security

The Reachy Mini daemon, Pollen's program that runs the robot, has no login. Any device on your Wi-Fi can use it to install code on the robot, move the motors, and watch the camera and hear the microphone, also in [privacy mode](../README.md#what-ricky-does). Code on the robot can read ricky's memory, conversations and API keys.

There are more ways in:

- Anyone in Bluetooth range with the PIN from the robot's label can move the robot to another Wi-Fi.
- When the robot has a Hugging Face token, anyone with that Hugging Face account can watch the camera and install code from the internet.
- When the robot starts without Wi-Fi, it starts a hotspot with the password `reachy-mini`. Anyone in range can join it.

## The security check

After each install, `ricky deploy` checks the robot. It tells you each risk that it finds, and asks before it fixes it:

```
Bluetooth is on. Anyone in range with the PIN from the robot's label can move the robot to another Wi-Fi and run reset scripts as root.
Turn off Bluetooth? [y/N]
```

If you answer no, the next deploy asks again. With `--local`, the deploy skips the SSH checks.

## SSH

When the robot has Pollen's default password, the deploy asks you for a new one. It copies your SSH key to the robot, and turns off password login only when your key works.

If your password is not Pollen's default, password login stays on at `10.42.0.1`, the robot's address on its hotspot. When the robot loses its Wi-Fi, join its hotspot, log in, and connect the robot to your Wi-Fi again:

```bash
ssh pollen@10.42.0.1
sudo nmcli device wifi connect "My Wi-Fi" password "my-wifi-password"
```

The SSH session ends when the robot leaves its hotspot.

To turn password login on again:

```bash
sudo rm /etc/ssh/sshd_config.d/ricky.conf
sudo systemctl reload ssh
```

## Firewall

The firewall lets only the robot itself use the daemon ports, 8000 and 8443, also on the hotspot. ricky runs on the robot, so it keeps working. Pollen's app stops working over the Wi-Fi. The firewall needs nftables on the robot: `sudo apt install nftables`.

To turn the firewall off:

```bash
sudo systemctl disable --now ricky-firewall
```

## Bluetooth

After the deploy turns Bluetooth off, a daemon update does not turn it on again. Without Bluetooth, set the Wi-Fi over SSH, as in [SSH](#ssh). To turn Bluetooth on again:

```bash
sudo rm /etc/systemd/system/reachy-mini-bluetooth.service.d/ricky.conf
sudo systemctl daemon-reload
sudo systemctl start reachy-mini-bluetooth
```

## Hugging Face

The deploy shows the Hugging Face account of the robot's token, and offers to delete the token. Without the token, Pollen's app cannot reach the robot from the internet. ricky does not need the token.

## What you do yourself

Put the robot on its own network, such as a guest Wi-Fi with client isolation, so that the devices of your guests cannot reach it. Make sure that your router forwards no port to the robot. Give the backup token access only to the backup folder, as in [Backups](backups.md).

## What stays open

Anyone who can be heard can talk to ricky, also a TV or a phone on speaker. ricky knows voices, but a voice is not a password. The person can ask what ricky remembers, have it describe the room, and set reminders.

Anyone who takes the robot gets its files and keys. The robot starts without a person, so it keeps its keys on its disk. Set a credit limit on the OpenRouter key, and give each other key the least access.
