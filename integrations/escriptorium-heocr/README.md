# eScriptorium with HeOCR

Run Hebrew OCR locally on one [eScriptorium](https://escriptorium-tutorial.readthedocs.io/en/latest/api/) document. This one-shot worker reads pages through the REST API, creates a fresh `HeOCR <unique ID>` transcription and verifies the text by reading it back. It requires no server plugin.

## Setup

Install Python 3.11 or later, Tesseract and its Hebrew language data. Install the worker from the root of this checkout into an isolated environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install ./integrations/escriptorium-heocr
```

Use an account that can read the images and edit the document. Get its API token from the account profile. Set the document's **read direction** to right-to-left in eScriptorium and select the Hebrew script. Finish image conversion and any segmentation jobs before running. Avoid concurrent edits.

In Bash, read the token without echoing it. Use the site root, including any deployment prefix, and the numeric document ID. Replace the example values below.

```bash
read -rs -p 'eScriptorium token: ' ESCRIPTORIUM_TOKEN
export ESCRIPTORIUM_TOKEN
escriptorium-heocr https://scribe.example.org 42 --dry-run
escriptorium-heocr https://scribe.example.org 42
unset ESCRIPTORIUM_TOKEN
```

The dry run performs OCR without writing. After a successful run, refresh the document editor and select the printed layer name. Each run creates a separate layer. The worker keeps images in memory, disables HeOCR's update check and model downloads, and sends results only to the configured origin. Use HTTPS. HTTP is accepted only on loopback for local testing. Redirects and external media hosts are refused. Use the final site URL. The worker accepts one image per part, up to 128 MiB and 80 megapixels.

## What changes on the server

- **Unsegmented page** — HeOCR identifies lines in reading order. The worker adds rectangular masks and estimated right-to-left baselines in image pixels together with the new text. Page segmentation is shared by all transcription layers in eScriptorium.
- **Already segmented page** — The worker uses the existing masks and their stored order. It crops each line and posts only new transcriptions for those line IDs. Generate masks in eScriptorium first if only baselines are present.
- Text stays in logical Unicode order, including numbers. The worker leaves document settings, prior text and existing geometry alone. It reports blank pages and stops on unread content or missing coordinates before creating the layer.

A document write spans several requests. A connection failure or concurrent edit can leave a partial layer. Check the printed layer ID and the document in eScriptorium before rerunning. The worker never retries a write or deletes data. Keep a backup of your document before adding shared segmentation.

## Tests

Run `python -m unittest discover -s integrations/escriptorium-heocr/tests` after installation. The offline tests use no server or remote models. For a local round trip, use a fresh [Docker installation](https://gitlab.com/scripta/escriptorium/-/wikis/docker-install) and a disposable document with two public-domain Hebrew pages. Leave the first unsegmented. Give the second line masks and some existing text. Run the dry run and the worker against `http://127.0.0.1:8080`. Check that the first page gained lines, both pages gained text in the same new layer and the original text and masks are unchanged.

To automate that last check, set `ESCRIPTORIUM_TOKEN` and run the following **instead of the manual run**, using a disposable local document containing only public-domain pages. This check writes a layer. Compare the text with the pages to check reading order.

```sh
python integrations/escriptorium-heocr/tests/check_instance.py http://127.0.0.1:8080 42
```
