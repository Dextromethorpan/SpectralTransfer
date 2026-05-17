# Spectral Transfer

Imposes the spectral character of a target recording (nature, environment)
onto a source recording (instrument, voice) in the STFT domain.

## Stack
C++20 · Qt6 · FFTW3 · PortAudio · libsndfile

## Build
```bash
mkdir build && cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE="../vcpkg/scripts/buildsystems/vcpkg.cmake"
cmake --build . --config Debug
```

## Usage
1. **LOAD SOURCE** — instrument or voice recording
2. **LOAD TARGET** — nature sound (forest, ocean, rain)
3. Adjust **MIX** — 0.0 = unchanged, 1.0 = full transfer
4. **▶ RESULT** to preview · **■ STOP** to pause · click again to resume
5. **SAVE RESULT** to export

## Noise sources
- [DEMAND dataset](https://zenodo.org/record/1227121) — 48 kHz environment recordings
- [Freesound.org](https://freesound.org) — CC-licensed nature sounds
- [BBC Sound Effects](https://sound-effects.bbcrewind.co.uk)