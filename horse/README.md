# The horse

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme:dark)" srcset="still-dark.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="still-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="dark.svg">
  <img src="light.svg" width="100%" alt="A galloping horse drawn with colorful text characters">
</picture>

Made by [Adilbek Bazarkulov](https://github.com/bazarkua) (@bazarkua) and Claude Opus 5.6.

You can use it, change it and share it for free, for anything. You do not have to ask me. If you use it, I would appreciate a credit to both of us:

```md
Horse by [@bazarkua](https://github.com/bazarkua) and Claude Opus 5.6
```

## Put it in your README

Copy the four SVG files into a folder `horse` in your repo and paste this:

```html
<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme:dark)" srcset="horse/still-dark.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="horse/still-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="horse/dark.svg">
  <img src="horse/light.svg" width="100%" alt="A galloping horse drawn with colorful text characters">
</picture>
```

GitHub shows the dark or the light version, whichever fits the theme of the reader. People who turned off animations get the still picture.

Keep `prefers-color-scheme:dark` in the first line without a space. With a space, GitHub shows the still picture to everyone who chose a dark theme in their GitHub settings.

## Make the same horse

The code draws exactly this horse. You need Python 3 and the font file `JetBrainsMono-Bold.ttf` from [JetBrains Mono](https://www.jetbrains.com/lp/mono/) next to `build.py`.

```sh
pip install numpy scipy numba opencv-python fonttools brotli pillow
python3 build.py
```

## Make your own with the prompt

This is the prompt I gave to Claude Opus 5.6 in Claude Code. I only took out the folder paths of my computer. The same prompt gives a new horse each time, so yours will look different.

````text
Make one animated, colorful ASCII art piece for the top of a GitHub profile README. It is the only thing there besides one small badge, so it must be striking at first sight. The owner grew up in Kyrgyzstan, a country of horse riders, and is an experienced designer.

Concept: one horse that gallops in place, drawn only with text characters, full of power and grace. Color flows through its body from head to tail like wind (for example deep blue to cyan, to violet, to pink, to warm gold), and characters fly off the mane, the tail and the hooves and fade behind it. Nothing else: no text, no name, no logo, no labels, no frame, no landscape, at most a few loose characters of ground that pass by. The owner rejected an earlier design because too much was going on, so it must be one clear subject with much quiet space around it.

The gallop must be right: a real four-beat gallop with a moment when all legs are off the ground, a moving back, head and neck that answer the stride, correct leg joints and proportions. Build it as a rigged body (joints with key poses for the phases of a gallop, soft body shapes as distance fields, a simple light so muscles and volume can be seen), then turn it into characters. Study the known phases of Muybridge's photographs from your own knowledge. If it does not look like a real horse in motion to a stranger, it has failed, so spend your effort there first with plain gray shapes, before any color.

It must be real ASCII art: a visible grid of characters, chosen by brightness and by the direction of edges (/ \ _ | ( ) and so on), not a filter over a picture. Do not use terracotta, ember orange, red gems or drifting orange ASCII clouds as the main look: that is the look of another product of the owner.

Work only in the folder horse/ . Do not push or publish anything, do not touch any git repo, and do not download anything.

Technical facts for GitHub READMEs: no scripts and no CSS in the README. A picture file in the repo works: SVG shown through <img> or <picture> plays CSS and SMIL animation, may not load outside files, and may contain data: images. Animated WebP and GIF work too. Good trick for smooth color with small files: a mask made of the text frames above a slowly moving color field. Choose the technique that looks best and stays light.
- Seamless loop: one stride about 0.6 to 0.8 seconds in slow, elegant motion if that looks better, with the color flow and the particles looping without a visible jump.
- Width 1280 or more in the file or vector, shown at about 850 px on desktop and about 310 px on a phone. Characters must still read as characters at 850. Height about 340 to 440 px at 850 wide.
- Two versions, for GitHub dark (#0d1117) and GitHub light (#ffffff) with transparent or matching background, each with colors made for its background. One still picture for people with reduced motion, in the most beautiful moment.
- Under 2 MB for each file, better under 1 MB. System monospace fonts differ, so use glyph outlines or a grid with fixed positions, so it looks the same everywhere.
- It must play smoothly: under about 30% of one CPU core in Chrome.

Tools on this Mac: node, python3 with Pillow and probably numpy, ffmpeg, magick, cwebp, img2webp, and installed Google Chrome through Playwright: require('@playwright/test') with chromium.launch({channel:'chrome'}). Keep each command under about a minute.

Look at your own screenshots at 850 px and 310 px, on both backgrounds and through the whole stride, and improve at least six rounds, critically, as an animator and art director would. Compare frame 0 with the last frame to prove the loop.

Deliver in that folder: dark.svg or dark.webp, light.*, still.*, preview.html that shows both at 850 and 310 px on their backgrounds, sheet.png with 8 phases of the stride in both versions, and the build script. Final answer: paths, file sizes, CPU use, what you like, and what is still weak. Say honestly if it does not look like a real horse.
````

After I saw the first draft, it got one more message:

````text
The owner saw a draft of your horse and likes it a lot: this is the design that goes live. Keep the look that is there now. Finish it: no change of concept, only polish, a seamless loop, dark and light files, the still picture, sizes and CPU use. Then report.
````
