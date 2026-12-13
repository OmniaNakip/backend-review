---
title: Mirsad Backend
sdk: gradio
sdk_version: 5.50.0
python_version: "3.10"
app_file: app.py
---

# Mirsad Backend

Arabic AI text detection and humanization API powered by AraBERT and AraT5.

## API

This Space exposes two Gradio API endpoints:

- `/detect`: accepts Arabic text and a detection threshold; returns the overall AI score and per-chunk scores.
- `/humanize`: accepts the chunks returned by `/detect` and a threshold; rewrites chunks classified above the threshold.

Use the Space's **Use via API** panel for generated JavaScript and Python examples. The HTTP API is queue-based.

## Configuration

Set these Space variables when the corresponding model is available:

- `DETECTOR_FOLDER_ID`: Google Drive folder ID containing the fine-tuned detector.
- `HUMANIZER_FOLDER_ID`: Google Drive folder ID containing the AraT5 humanizer model.

The detector folder ID has a project default. Humanization remains unavailable until `HUMANIZER_FOLDER_ID` is configured.
