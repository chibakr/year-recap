# Year recap

Turn your own clips, photos and song into a fast 2026 recap video, with Claude doing the editing.

The year fills up with pieces of your clips, one digit at a time. Then come fast cuts on the beat, stacked windows, a clip that grows into a white flash, and a dark finish. The video is about 20 seconds long.

It's free. There are no accounts to make and no API keys.

## What you need

- **A computer.** It doesn't work on a phone.
- **Claude Code.** That's the Code tab in the [Claude desktop app](https://claude.com/download), or Claude Code in the terminal. You need a paid Claude plan. A normal Claude chat can't do this, because the skill has to open files and run code on your computer.
- **One folder with your clips and photos.** 20 to 60 is a good number. If they're on your phone, copy them to your computer first.
- **Your song, as a file.** Or skip it and add the song in Instagram or TikTok when you post.

## Set it up

1. Open Claude Code. In the desktop app, click **Code**, choose **Local** and pick the folder with your clips.
2. Paste this and send it:

```
Install the year-recap skill from https://github.com/chibakr/year-recap into my ~/.claude/skills/year-recap folder. Then read its SKILL.md and use it to make my 2026 recap video. Ask me before you install anything else.
```

That's the whole setup. Next time, just say "make my 2026 recap".

**In the terminal** you can install it as a plugin instead. Paste this in Claude Code, then say "make my 2026 recap":

```
/plugin install year-recap --marketplace chibakr/year-recap
```

## What Claude asks you

You pick from choices, or type your own answer:

- Where your clips are
- What the big letters should say: 2026, or your own word up to 8 letters
- Which song
- Tall for Reels and TikTok, or wide for YouTube
- If it's OK to install the free tools it needs
- Which face to follow, after it looks through your clips
- Action clips, calm clips or a mix

Your video is saved in a new folder called `year-recap`. To change it, tell Claude things like "swap cut 12 for the beach clip", "start the song at 45 seconds" or "give me a different mix of clips".

## What it installs

Claude lists these and waits for your yes. They take about 400 MB.

- **uv** runs the video editor. It also gets its own copy of **Python** if yours is old or missing.
- **ffmpeg** opens your clips and saves the video.
- **OpenCV, NumPy and Pillow** find faces and put the pictures together.
- **SFace** matches faces, so the edit follows you and not someone else.

## Your clips

The editing happens on your computer, and your originals aren't changed or deleted. Claude does look at small pictures from your clips, to tell people apart and check the cuts.

## What it can't do

- It can't get clips out of Instagram, Google Photos or Apple Photos. Save them to a folder first.
- It doesn't come with music. Use a song you have the right to use.
- It doesn't post the video for you.
- Old or tiny clips look soft when they fill the screen.

## What's in here

- `SKILL.md`: the steps Claude follows
- `scripts/recap.py`: the video editor
- `assets/`: the Anton font (SIL Open Font License) and the YuNet face finder (MIT), each with its licence
- `.claude-plugin/`: lets Claude Code install this as a plugin

On first use the editor downloads the SFace face matcher (Apache 2.0) from OpenCV's public files and checks it's the exact file expected before using it.
