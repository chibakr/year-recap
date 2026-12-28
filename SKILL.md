---
name: year-recap
description: Turns the user's own video clips and photos into a fast year recap edit, cut to the beat of their song. The year (or a word) fills with pieces of their clips, then come fast cuts, stacked windows, a growing clip, a white flash and a dark finish. Use when someone says "2026 recap", "year recap", "make my recap video", "year in review video", "highlight edit" or "/year-recap".
---

# Year recap

You make one finished video from the user's own clips, photos and song. Everything runs on their computer with free tools. No accounts, no API keys, and the editor never uploads their clips.

The person you are helping is probably not technical. Use short, plain sentences. Don't show them code or file contents.

`SKILL_DIR` below is the folder this file is in. `UV` is `uv`, or `~/.local/bin/uv` if `uv` is not found right after installing it.

## 0. Can this app do it?

You need to run commands and read files on their computer. If you can't, stop and say: "This needs Claude Code: the Code tab in the Claude desktop app, or Claude Code in the terminal. It can't run in a normal Claude chat or on a phone."

## 1. Ask the first questions

First look for folders that hold videos (the current folder, Desktop, Downloads, Movies or Videos), so the folder choices are real. Only count files and note any song files. Don't open anything.

Then use the AskUserQuestion tool, all four in one go. If that tool isn't available, ask the same questions as a numbered list.

1. **Where are your clips?** The best two folders you found, with how many videos each has. They can type any other folder.
2. **What should the big letters say?** This year, last year, or their own word (up to 8 letters).
3. **Which song?** Any song files you found, by name, and "No song, I'll add it in the app when I post". They can type where a song file is.
4. **What shape?** "Tall for Reels, TikTok and Shorts: a wide picture with black above and below", or "Wide for YouTube: fills the whole screen".

If their clips are only in Apple Photos, Google Photos or on their phone, tell them to export or copy about 20 to 60 of them into one folder first. Then carry on.

## 2. Check what's missing, and ask before installing

Check for uv (`uv --version`). The other tools come with the first run. Tell them what is needed, one plain reason each:

- **uv**: runs the video editor and keeps its parts away from the rest of the computer. (Leave this out if they have it.)
- **Python**: the editor is written in it. uv gets its own private copy if the computer's is missing or old.
- **ffmpeg**: opens the clips and saves the finished video.
- **OpenCV, NumPy and Pillow** (with its iPhone photo add-on): find faces and put the pictures together.
- **SFace**: a 10 MB face matcher, so the edit follows one person and not someone else.

All free, about 400 MB of space in total, and they all run on the computer. Also tell them you will look at small pictures from their clips, to tell people apart and check the cuts. Then ask with AskUserQuestion: "OK to install these?" with "Yes, install them" and "No, stop here". **Install nothing until they say yes.** If they say no, stop and tell them nothing was changed.

To install uv, use the first one that fits:
- Mac with Homebrew: `brew install uv`
- Windows: `winget install --id=astral-sh.uv -e`
- Anything else: download the official installer from https://astral.sh/uv/install.sh to a temporary file, then run that file with `sh`.

If a later step fails because something else is missing, name it, say why it's needed, and ask again before installing it.

## 3. Look through the clips

Run this from the folder where the video should be saved (the current folder is fine). Run it in the background, because it can take a few minutes, and tell them that.

```
UV run --script "SKILL_DIR/scripts/recap.py" scan "CLIPS_FOLDER"
```

It prints how many clips and people it found. It uses up to 150 files. With under 10 clips, warn them that clips will repeat a lot.

## 4. Ask the last two questions

Look at `year-recap/people.jpg` yourself. Each row is one person with a number. Then ask with AskUserQuestion:

1. **Which face should the edit follow?** One choice per person, up to three. Describe what you see so they can tell who is who, like "Person 1: short dark hair, black jacket, in 14 clips". Don't guess names. Always add "No one in particular". If one person is clearly in two rows, offer them once and use both numbers. Skip this question if no faces were found.
2. **What kind of clips are these?** "Mostly action (sports, dancing, tricks)", "Mostly calm (talking, travel, friends)", or "A mix".

## 5. Make the video

```
UV run --script "SKILL_DIR/scripts/recap.py" make --word 2026 --song "SONG_FILE" --person 1 --style mix --shape vertical
```

- `--song none` if they'll add it later.
- `--person` is the row number (`2,3` if one person has two rows), `any` for "no one in particular", or `none` if no faces were found.
- `--style` is `action`, `calm` or `mix`. `--shape` is `vertical` or `wide`.
- `--song-start 42` starts the song at second 42. Leave it out and the best part is picked.

Run this in the background too.

## 6. Check it before you show it

Open `year-recap/cuts.jpg` and look at every numbered cut. Fix the bad ones: a blurry or empty picture, the wrong person, or a face cut off. The result also lists which cuts have the face off centre.

```
UV run --script "SKILL_DIR/scripts/recap.py" swap "12=beach.mp4@3.5" "31=kick.mp4@2.1!"
```

That puts beach.mp4 at 3.5 seconds in cut 12. The `!` means that second is an impact, so it lands in the middle of the cut. Do one round of swaps, with all of them in one command. It makes the video again, so run it in the background too. Skip this if the cuts look good.

Then tell them where the video is and how long it is, and open it for them if you can. Tell them they can say things like "swap cut 12", "start the song later" or "follow someone else". For a different mix, run step 5 again with `--seed 2`.

## Good to know

- It can't pull clips out of Instagram, Google Photos or Apple Photos. They need to be files in a folder.
- It doesn't come with music. If they post with a song, they need the right to use it. Adding it inside the app they post from is the easy way.
- It never changes or deletes their clips. It only writes to the `year-recap` folder.
- It doesn't post anything.
- Small or old clips look soft when they fill the screen.
