# Birdsong ID

Identifies birds from their sound. It runs entirely in the browser: audio is analysed on the device and never uploaded.

- Listen live through the microphone, or choose a recording (MP3, M4A, WAV; up to 5 minutes).
- Each species is listed with a confidence score and the moments it was heard, on the same time axis as the sonogram.
- A location filter holds back species that are unlikely at the chosen place and time of year.
- Works offline after the first visit and can be added to a phone's home screen.

## Install on an iPhone

1. Open the site in Safari.
2. Tap Share, then "Add to Home Screen".
3. Open Birdsong ID from the home screen and allow the microphone when asked.

The first visit downloads about 45 MB of model data.

## Run locally

```
python3 -m http.server 8000
```

Then open http://localhost:8000. Opening `index.html` directly from disk does not work, because browsers block the model files and the microphone on `file://` pages.

## Credits and licences

- Recognition model: [BirdNET](https://birdnet.cornell.edu/) v2.4 by the K. Lisa Yang Center for Conservation Bioacoustics at the Cornell Lab of Ornithology and Chemnitz University of Technology, licensed CC BY-SA 4.0. The weights in `models/` are the BirdNET TensorFlow.js model converted to half precision and stored as base64 text; they remain under CC BY-SA 4.0.
- Browser inference code in `js/engine.js` is adapted from [georg95/birdnet-web](https://github.com/georg95/birdnet-web) and [birdnet-team/real-time-pwa](https://github.com/birdnet-team/real-time-pwa) (MIT).
- Example recording: the sample soundscape from [birdnet-team/BirdNET-Analyzer](https://github.com/birdnet-team/BirdNET-Analyzer).
- Place names: [GeoNames](https://www.geonames.org/) (CC BY 4.0), towns of 5,000 people or more.
- [TensorFlow.js](https://www.tensorflow.org/js) (Apache 2.0).

Scores are BirdNET confidence values, not probabilities. Treat low scores as suggestions.
