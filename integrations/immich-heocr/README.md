# Hebrew OCR for Immich

This experimental proxy runs Hebrew text detection and recognition locally on
CPU. Immich keeps its own upload, indexing, search and overlay UI. No changes
to the Immich server or its database are required. Tested with Immich **v3.4.3**.

**Use a disposable library first.** The machine learning URL applies to the
entire instance. All OCR jobs use the Hebrew reader, including non-Hebrew
photos. There is no language selector. Reprocessing replaces prior OCR.

## Try the local demo

From this directory, with Docker Compose v2 installed, choose a fresh password
and keep it for the lifetime of the demo.

```sh
export DB_PASSWORD="$(openssl rand -hex 24)"
docker compose up -d --build
```

1. Open [localhost:2283](http://127.0.0.1:2283), create the demo administrator,
   and go to **Administration → Settings → Machine Learning**.
2. Replace the entire list of machine learning URLs with
   `http://immich-heocr:3003`. Keep machine learning and OCR enabled. Leave
   the stock OCR model name in place. The proxy selects its own weights.
   Save before uploading anything.
3. For an OCR-only demo disable smart search, duplicate detection and face
   recognition. Otherwise those jobs can download models in the stock service.
4. Upload an image. After the OCR job completes, use the **OCR** search field
   and turn on the text overlay in the photo viewer.

Only the web port is published, on loopback. Set `IMMICH_PORT` before starting
to use another port. Stop with `docker compose down`. That preserves the demo
volumes. The demo database and media are separate from any existing library.

For an existing v3.4.3 Compose installation, copy **only** the `immich-heocr`
service into its Compose file. Change `build: .` to the absolute path of this
directory. Put it on the same private network as `immich-server` and
`immich-machine-learning`, keeping that stock service name. Start the new
service, then follow step 2. Never expose either ML endpoint to the internet.
To roll back, restore the previous URL list and rerun OCR for affected assets.

## What crosses the proxy

- `GET /ping` returns `pong` after both local models load. It does not test
  stock ML health. An OCR request is `POST /predict` with a multipart `image`
  and an `entries` JSON field whose sole task is `ocr`. Other tasks, including
  CLIP, face recognition and mixed requests, go to stock ML. The proxy preserves
  the multipart bytes and upstream status. It does not forward credentials.
- The proxy accepts JPEG, PNG and WebP previews up to 32 megapixels. The
  request limit is 32 MiB. `maxResolution` caps the working preview's long
  edge at up to 4096 pixels. The detector uses its own fixed inference grid.
  Each detected piece gives one logical-order string and eight normalized
  coordinates, clockwise from the top left. Width and height describe the
  input preview. Boxes cover pieces of text, not necessarily individual words.
- `boxScore` is the mean detector probability of foreground pixels inside the
  oriented box, using HeOCR's foreground threshold. `textScore` is the reader's
  mean winning probability across nonblank CTC frames. These are model signals,
  not calibrated probabilities of correct results. Both `minScore` filters
  apply in addition to HeOCR's own detector filters. Unscored and empty
  readings are omitted. Empty OCR returns four empty arrays. Failures return
  HTTP errors rather than successful blank readings.
- The `heocr==0.4.17` wheel supplies both ONNX models. The loader verifies
  SHA-256 before serving. The adapter invokes only the CPU detector and line
  reader, with no VLM, Tesseract process or runtime model download. It uses
  version-specific HeOCR internals. Recheck both contracts on upgrades.

| Model | SHA-256 |
| --- | --- |
| `ppocrv5_mobile_det` | `a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d` |
| `heocr_lines_modern` | `e541e4b3c271e75876200eba6d406a6c955f9ed9206d99d72632ad549f9ebd18` |

## Reproduce the checks

Run the offline contract tests inside the running adapter.

```sh
docker compose exec -T immich-heocr python - < tests/test_proxy.py
```

For the opt-in end-to-end check use an empty demo, a local Python installation
with HTTPX and Pillow with libraqm, and a Hebrew TrueType font. Set
`IMMICH_DEMO_KEY` privately to a temporary demo API key with asset upload,
read and view permissions. The script contacts only the loopback web port.

```sh
font=/path/to/Hebrew-font.ttf
python tests/smoke.py "$font"
# Use the two printed IDs after Immich finishes OCR.
mkdir -p /tmp/immich-demo-overlays
python tests/smoke.py "$font" --verify SIGN_ID RECEIPT_ID --overlays /tmp/immich-demo-overlays
```

The script renders tilted synthetic JPEGs. It requires each Hebrew OCR search
to return just its intended asset, then checks the stored polygon against the
independent ink mask. At least 95% of the target ink must fall inside the
polygon and the polygon area must be at most twice the word's bounding area.
On v3.4.3 with Arial, `ירושלים` found the sign and `חשבונית` found the receipt.
Both covered 100% of the target ink. These two examples verify wiring and
coordinates only. Revoke the demo key after testing.
