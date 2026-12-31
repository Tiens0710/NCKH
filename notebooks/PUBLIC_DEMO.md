# Public demo: viewing + guest uploads

Public page: https://frontend-peach-zeta-37.vercel.app/workspace

Use **Giám sát → Tải video lên** to submit a new job.
When the job completes, choose **Xem trên Giám sát** to open the result.
Precomputed replays are available separately in the trial area. Basic clothing
search runs locally in the browser.

## Current web workflow

The worker notebook uses the People checkpoint from MOT17 v7 (30 epochs), with
confidence 0.50. To enable distant crops on a fixed camera, set
`FAR_ROIS_BY_CAMERA` in the setup cell using the exact name supplied with
that camera's job input and up to two normalized `[x1, y1, x2, y2]` regions.
For example, the measured MOT17-02 scene used
`{"MOT17-02": [[.19, .32, .52, .68], [.45, .32, .72, .63]]}`.
Use that mapping for the original MOT17-02 view only. Choose separate regions
for other views and leave the mapping empty until their framing is known.
To serve jobs, start the setup, preflight and worker cells in the updated
interactive Kaggle GPU session with `RUN_WEB_WORKER = True`.

### Sample catalog and historical verification

The public catalog now adds eight sets from two explicitly shareable non-commercial sources:

- i.c.sens MuVi, sequences 0000 and 0004: three real camera views each, six seconds, 4 FPS. Original left stereo images are aligned by supplied GPS timestamps, nearest-frame mismatch <60 ms. Credit: Uyen Nguyen (2020), LUIS, DOI 10.25835/0082741. License CC BY-NC 3.0: https://creativecommons.org/licenses/by-nc/3.0/. Official dataset: https://data.uni-hannover.de/en/dataset/multi-view-pedestrian-tracking.
- PersonPath22 core videos 00186, 00176, 00194, 00196, 00209, 00191: shopping mall, dusk street, riverside promenade, evening square, building entrance and city traffic. Two **simulated** crops per video, eight seconds, 6 FPS. These are not independent cameras, and different original videos must not be treated as the same person. Credit: Bing Shuai, Alessandro Bergamo, Uta Buechler, Andrew Berneshawi, Alyssa Boden, Joseph Tighe, ECCV 2022 / Amazon Science. License CC BY-NC 4.0: https://creativecommons.org/licenses/by-nc/4.0/. Official dataset: https://amazon-science.github.io/tracking-dataset/personpath22.html.

This public page is a non-commercial research demonstration. It provides anonymous object tracking, temporary IDs and color heuristics only, not biometric identification. Attribution, original source, license links and the exact excerpt/crop/resize/frame-rate transformations are displayed beside each sample and included in `public/demo/samples/OPEN-DATA-ATTRIBUTION.json` and result source metadata. Attribution does not imply endorsement by the dataset creators.

Prepare/re-publish with `scripts/prepare_open_samples.py --publish` after fetching the small PersonPath core members with `scripts/preview_open_samples.py`. `HTTPRangeReader` reads selected ZIP members only; never downloads the 11–12 GB source archives in full. No external PersonPath videos requiring separately negotiated rights are included.

EPFL remains private under `artifacts/epfl-research-samples`, excluded from public assets/deployment and from the active catalog. Its API sample IDs are rejected. The 2 pre-existing hallway simulation choices remain for backwards compatibility.

Live validation: job `f88659d4-45f9-4fe7-b34e-809c9f3b9617`, sample `icsens-0004`, was submitted from the public UI and processed by the restarted Kaggle worker. All three six-second result videos loaded with readyState 4 and no media error. Output reported 43 short tracklets and zero inter-camera candidate links; these are not 43 unique people and no identity accuracy is claimed. The non-overlap-only associator does not support overlapping simultaneous-camera Re-ID. This dataset deliberately exposes tracker fragmentation under challenging inputs rather than substituting precomputed perfect results.

### Historical sample submission workflow

`/demo` starts with raw-input selection, not the precomputed MARS viewer. Select a sample set and click **Chạy AI trên Kaggle**. Preview playback only plays raw video; it does not queue work. Every run creates a fresh job and the backend signs the allowlisted raw Storage objects for the existing Kaggle worker. No saved result JSON or annotated video is used as an input. Uploaded-user-video mode remains available.

The two sample sets are variants of the same public hallway clip (different crops/transforms), not diverse independent real cameras. This limitation is visible next to the selector. Publish inputs with `scripts/prepare_demo_samples.py`; expected raw sizes are pinned in `frontend/lib/demo-samples.ts`. Never replace these assets with annotated output.

Completed results restored from sessionStorage stay hidden by default behind **Xem lại kết quả cũ**. Clicking **Chạy AI** clears the displayed old result immediately. A result appears automatically only for the active new job (or an explicitly resumed in-progress job).

Verified raw-sample run on 2026-10-19: selected `hallway-three` in the public UI, confirmed zero result panels before clicking Run, then created new job `283b3681-cb78-422c-a25f-f6c2fc2dbf19`. Kaggle logged start/loading/completed for this ID and returned 3 tracks / 2 candidate links. All 3 result videos loaded (3 seconds each, readyState 4, no media errors). This was a fresh inference run, not the older `786a2758` upload result. Six queue/routing tests, nine Python video/color tests, scoped ESLint, TypeScript and the Vercel production build passed.

Configured demo project: `nckh-multicam-demo` (`mryyvzijfdbbhczbjobh`). This is separate from `anuong`, `MTPC`, and the old unavailable Supabase project.
Its credentials are kept in ignored `.cache/live-demo-credentials.json`; root `.env` was intentionally not overwritten.

## Architecture

Guest browser → Next.js job API → private Supabase Storage queue → Kaggle GPU worker → signed result videos + JSON.

The precomputed MARS viewer is independent and remains available when Kaggle is offline. Uploaded videos have a separate result section, never the old MARS result.

## Deployment requirements

The project owner must explicitly approve copying the existing Supabase server secret into Vercel production. Until configured, the page shows the worker as offline and disables submission. Do not imply uploads have been tested on production before an actual round trip completes.

1. Initial setup: run `scripts/configure_live_demo.py --credentials-file .cache/live-demo-credentials.json --deploy-env` with the workspace virtualenv, only after approval. Creates a private `multicam-demo` bucket and configures server-only `SUPABASE_URL`, `SUPABASE_SECRET_KEY`, `MULTICAM_WORKER_TOKEN` in the linked Vercel project. This initial setup has already been completed for the new demo project; do not rerun it blindly because environment names now exist. Never print values.
2. Deploy the frontend to production.
3. Generate/import `public_demo_worker.ipynb` using `notebooks/workers/build_public_demo_worker.py`. Enable GPU + Internet. In Kaggle, add the secret `MULTICAM_WORKER_TOKEN` under **Add-ons → Secrets** and attach it to this notebook once. The worker cell reads it through Kaggle's `UserSecretsClient`, so subsequent starts need no token prompt and the value is not in notebook source or output. A local token copy is stored under ignored `.cache/multicam-worker-token`; it is not a Supabase admin key. Do not print or commit the secret.
4. Confirm the public page says Kaggle is online. Upload 2–3 short authorized videos, wait for completion, play annotated clips and download the job-specific JSON.

## Limits and privacy

- 2–3 videos/job, 48 MiB each. The worker processes up to 30 seconds per clip at up to 10 FPS. The long edge is capped at 1280 px, or 1920 px when far-region crops are configured.
- Twenty job creations/IP/day, thirty overall/day. Quotas reset at 00:00 UTC (07:00 Vietnam time), are durable and atomically reserved; failed uploads can consume a quota slot. Previously used slots are preserved when limits increase.

### Person search and focus

#### Gemini query understanding (local implementation; activation requires a working project)

`GEMINI_API_KEY` is server-only. `/api/demo/jobs/[id]/search` requires the completed job's browser capability before calling `gemini-2.5-flash`. Only the query text is sent to Google, never videos, photos, track data or job tokens. Structured output is validated; color inclusion/exclusion and OR alternatives are supported. Unknown colors cannot satisfy exclusions. Unsupported attributes and ambiguous requests return clarification, not a silently broadened result. No embedding model is claimed.

Private Storage keeps HMAC-keyed parsed-intent cache for 24 hours without raw queries; cache hits avoid provider calls. Project-wide durable limits are 4 uncached requests/minute and 20/day (application UTC day, not Google's quota reset); Google may enforce lower limits. Concurrent identical calls in one instance share a promise. Provider errors are sanitized; no key is bundled into client code. Replacing a disclosed key with another key in the same denied project will not necessarily restore access.

Activation status: the live parser probe returned HTTP 403 `PERMISSION_DENIED`, with Google's message `Your project has been denied access. Please contact support.` Model metadata GET succeeded but did not establish inference access. The new code is not deployed, the key is not installed in Vercel, and production remains on its prior working search until a permitted Google project is configured. Configure a replacement through the hosting service's secret environment UI, not public source or chat. `frontend/scripts/probe-gemini-search.cjs` runs one generic live text probe; offline tests require no key.

The public worker quality profile retains up to 1280px on the long edge, processes every normalized frame (stride 1) at up to 10 FPS without upsampling low-FPS input, and uses RF-DETR Medium at 768px inference resolution. Threshold remains 0.4. The 30-second input and 10-minute child-process limits remain in force. Other manifests retain the default 576px model resolution unless explicitly configured. Higher sampling/resolution is not proof of better precision/recall; validate against labeled data.

Completed jobs expose BM25 search (k1=1.2, b=0.75) over track-level upper/lower clothing colors and camera/local IDs. Vietnamese accents and English color aliases are normalized. Attribute terms are bound to body parts; every requested term must match, so a partial outfit is not presented as a full match. Scores are lexical ranking, not identity confidence. Unsupported attributes do not produce invented matches.

New worker exports contain both annotated `CAM-N.mp4` and clean normalized `CAM-N-raw.mp4`. The authenticated result endpoint signs only those job-specific files. The browser draws temporary IDs on a canvas over the clean video using sampled detections. A single search bar submits on Enter or Search: matching track IDs are automatically applied to each camera and the player seeks the first matching observation. Multiple matches stay visible rather than arbitrarily selecting one identity. No track list or BM25 scores are shown. Stale detections disappear. Clear search restores all boxes. Native video fullscreen is replaced by wrapper fullscreen to preserve the overlay. Older jobs without clean video remain viewable but require rerunning AI for search. This is not biometric identification or trained cross-camera Re-ID.
- Direct path-scoped signed uploads bypass the web function request-size limit. Browser never receives the Supabase admin key or worker token.
- An incomplete upload keeps its per-job access capability. After a network timeout, the guest can confirm previously uploaded files again. The server checks all sizes before queueing, so this cannot enqueue missing files.
- The legacy `/api` proxy must stay under `rewrites().fallback`. Array-form/afterFiles rewrites hijack the native dynamic `/api/demo/jobs/[id]` route and break status/finalization.
- Job IDs alone cannot read results. A per-job bearer capability is kept in browser sessionStorage. Results are not in the public gallery. Read capability expires after 24 hours; signed media URLs expire after one hour.
- Storage is not automatically purged yet. UI discloses storage until deletion and offers deletion after completion/failure. Do not upload sensitive or private footage. Set a retention cleanup policy before wider release.
- Worker heartbeat every ~5 seconds, UI status poll every 5 seconds. Offline submission is disabled. Missing processing heartbeat for 2 minutes is shown as failure, not indefinite progress.
- GPU subprocess is stopped at a ten-minute processing deadline; per-job temporary clips are removed and a local diagnostic log is retained. Kaggle runtime interruptions cannot preserve in-memory work.
- Appearance/color matches are candidate links, not verified person identity. No facial identification or neural Re-ID model is added.

## Verification

Local: `node --test tests/demo-queue.test.cjs` from frontend; workspace Python `-m unittest tests.test_remote_demo_worker tests.test_multicam_clothing tests.test_clothing_colors`.

The queue unit test mocks Storage; preprocessing tests run actual CPU video encoding. These are not substitutes for a live Kaggle round trip.

### Verified live round trip — 2026-10-19

Job `786a2758-17ca-4921-ada6-2b27f88dde90`: two authorized three-second simulation clips uploaded through the public browser UI, verified in private Storage, queued, processed on Kaggle, and displayed back in the same guest browser session. Result: 2 tracks, 1 appearance candidate link, 3.8 measured pipeline FPS for this tiny run (not a performance benchmark). Both annotated videos decoded at 768×432, 3 seconds, readyState 4, no browser media errors; playback was verified for both. Proof: `artifacts/live-demo-upload-completed.png`.

During this test, legacy array-form rewrites were found to intercept the native dynamic job route. Moving the proxy to fallback fixed submit/status; the same uploaded job was finalized without reuploading. A regression test now checks this configuration. The browser also retains a recovery/finalization action after a transport timeout.

The public worker cell was appended to the existing MARS test notebook without deleting earlier results. It must remain running for new uploads; the static viewer does not need Kaggle. No Supabase admin credential is stored in notebook source; the worker uses its own token through an input prompt.
