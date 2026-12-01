#set page(paper: "a4", margin: 1.4cm)
#set text(font: "Segoe UI", size: 9.5pt, fill: rgb("#0F172A"))

#text(size: 16pt, weight: "bold")[Sukio Platform — Software Test Cases Specification]
#v(0.15cm)
#text(size: 9.5pt, fill: rgb("#475569"))[Course: UCS503P Software Engineering | Team: Keshav Juneja (1024030692), Satwik Sinha (1024030699)]
#v(0.4cm)

#table(
  columns: (auto, 1.3fr, 2.2fr, 1.8fr, auto),
  inset: 6pt,
  stroke: 0.5pt + rgb("#CBD5E1"),
  fill: (_, row) => if row == 0 { rgb("#EFF6FF") } else { white },
  [*TC ID*], [*Suite / Module*], [*Test Scenario & Action*], [*Expected Result*], [*Status*],
  [TC-01], [Datasets (`demo-datasets`)], [Navigate to `/datasets`], [Diagnostics controls & 5 benchmark buttons render], [PASS],
  [TC-02], [Datasets (`demo-datasets`)], [Click benchmark button (`titanic`, `iris`)], [HTMX swaps `#dataset-table-body` with ingested row], [PASS],
  [TC-03], [Datasets (`demo-datasets`)], [Upload custom CSV with `target_column`], [File parsed via POI/CSV; clean name & quality score], [PASS],
  [TC-04], [Datasets (`demo-datasets`)], [GET `/api/datasets` & quality report], [JSON list & composite quality score returned], [PASS],
  [TC-05], [Training (`demo-training`)], [Navigate to `/training`], [Candidate model checkboxes & Optuna budget render], [PASS],
  [TC-06], [Training (`demo-training`)], [Submit classification job via HTMX], [Job queued, progress polled, models persisted], [PASS],
  [TC-07], [Training (`demo-training`)], [Submit regression job via HTMX], [Regression metrics (RMSE/R²) recorded], [PASS],
  [TC-08], [Training (`demo-training`)], [POST `/api/training/launch`], [Returns 200/202 with valid `jobId`], [PASS],
  [TC-09], [Models (`demo-models`)], [Navigate to `/models`], [Leaderboard table & SHAP/LIME section render], [PASS],
  [TC-10], [Models (`demo-models`)], [Click Predict link for model], [Navigates to `/predict?model_id=<id>` pre-filled], [PASS],
  [TC-11], [Models (`demo-models`)], [GET `/api/models` & SHAP endpoint], [Returns ranked models & feature attributions], [PASS],
  [TC-12], [Predict (`demo-predict`)], [Navigate to `/predict`], [Model ID input, dropdown & JSON textarea render], [PASS],
  [TC-13], [Predict (`demo-predict`)], [Submit JSON feature vector], [HTMX updates `#prediction-result` with verdict], [PASS],
  [TC-14], [Predict (`demo-predict`)], [POST `/api/predict` invalid ID], [Returns 404 Not Found cleanly], [PASS],
  [TC-15], [Marketplace (`marketplace-vision`)], [Browse `/marketplace` & filter modality], [8 seeded listings render & filter accurately], [PASS],
  [TC-16], [Marketplace (`marketplace-vision`)], [Open `/marketplace/{id}` detail card], [Audit specs, framework & download button render], [PASS],
  [TC-17], [Marketplace (`marketplace-vision`)], [Load MNIST benchmark dataset], [VISION modality badge & sample count shown], [PASS],
  [TC-18], [Marketplace (`marketplace-vision`)], [Click Find Better Model bridge], [Shortlist recommendation banner displayed], [PASS],
  [TC-19], [Marketplace (`marketplace-vision`)], [Run Computer Vision ONNX sandbox], [Predicted digit/class, confidence & preview render], [PASS],
  [TC-20], [Hire (`marketplace-vision`)], [Post commission RFP on `/hire`], [Commission listed under Active Commission Board], [PASS],
  [TC-21], [Hire (`marketplace-vision`)], [Submit expert proposal bid], [Proposal rendered under target commission], [PASS],
  [TC-22], [Edge & XAI (`sota-xai-edge`)], [Select local CSV in `/datasets`], [In-browser CSV sniffer displays schema preview], [PASS],
  [TC-23], [Edge & XAI (`sota-xai-edge`)], [Run Tabular prediction on `/predict`], [Conformal Prediction Set (90%) & DiCE recourse], [PASS],
  [TC-24], [Edge & XAI (`sota-xai-edge`)], [GET `/api/showcase/tours`], [Verified interactive tours & benchmarks returned], [PASS],
  [TC-25], [Edge & XAI (`sota-xai-edge`)], [GET `/api/marketplace/{id}/download`], [Streams genuine `.onnx`/`.bin` binary bytes], [PASS],
  [TC-26], [Edge & XAI (`sota-xai-edge`)], [GET `/api/training/gpu-diagnostics`], [Audits GPU status & honest fallback reason], [PASS],
  [TC-27], [Edge & XAI (`sota-xai-edge`)], [GET `/api/showcase/research-benchmarks`], [Returns 9-benchmark catalog with tiers], [PASS],
  [TC-28], [Edge & XAI (`sota-xai-edge`)], [Run NLP Text Saliency on `/predict`], [Prediction & token attribution pills render], [PASS],
  [TC-29], [Edge & XAI (`sota-xai-edge`)], [Run Defect Vision inference on `/predict`], [Defect class & Grad-CAM overlay render], [PASS],
  [TC-30], [Regression (`user-issue`)], [Load Titanic & manual CSV upload], [Clean dataset names without raw JSON dumps], [PASS],
  [TC-31], [Regression (`user-issue`)], [End-to-end Train -> Models -> Predict], [Full pipeline completes with valid champion], [PASS],
)
