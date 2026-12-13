# SMS Spam Detector

**Aamir Arshad** · [LinkedIn](https://www.linkedin.com/in/aamir-arshad-40531725a/) · [GitHub](https://github.com/amirarshad52) · [Repository](https://github.com/amirarshad52/SMS-Spam-Collection-Dataset)

Paste an English SMS, choose **Check message**, and see whether the model flags it as spam. Try **Prize offer** and **Casual chat** to compare the two outcomes. The app returns **Unsure** when it recognizes no text patterns.

![The SMS Spam Detector flagging a cash prize message](SMS%20prediction%20web.png)

## Run the app

**Browser only** — Extract the ZIP and open `index.html` in a modern browser. Keep `weights.js` beside it. The browser computes predictions locally without sending the message to a server.

**Python app** — If local files are blocked or you want the API, double-click `start.bat` on Windows or run `python3 app.py` on macOS/Linux. Use Python 3.11 or 3.12. No pip packages are required for inference. Open the URL printed in the terminal if the browser does not launch. Press Ctrl+C to stop.

**GitHub Pages** — After pushing the new files, go to Settings → Pages → Deploy from a branch → main → / (root) → Save. The browser version runs at https://amirarshad52.github.io/SMS-Spam-Collection-Dataset/ once deployment succeeds. Pages serves static files only. Review dataset permissions and personal information before publishing.

## How it works

The model looks for overlapping sequences of three to five characters. TF-IDF weights these patterns and a linear support vector machine classifies the message. The browser uses weights.js and the Python API reads model.json.gz. Retraining regenerates both files.

## Evaluation

The original notebook was rerun from source, including its model save/reload check. See [baseline.txt](baseline.txt). The supplied pickle was replaced with a portable gzip JSON model. The original notebook, project scope and CSV are under original/. Run the notebook from that directory with pandas, numpy, matplotlib, joblib, scikit-learn and Jupyter to reproduce the old experiment.

| Run | Accuracy | Spam caught | Normal flagged |
|---|---:|---:|---:|
| Original word SVM, selected on the 20% test split | 98.16% | 115/131 | 3/903 |
| App, pooled five-fold predictions | 98.91% | 594/642 | 4/4515 |

The original selection used the test set and weighted averages can conceal missed spam. The app normalizes case and whitespace, removes duplicate messages (5,572 to 5,157), and fits character TF-IDF (3–5 characters) and a balanced Linear SVM separately inside each stratified fold. Each message is evaluated once outside its training fold. Spam precision was 99.33%, recall 92.52% and F1 95.81%. 48 spam messages were missed. Four normal messages returned unknown and counted as errors. See metrics.json for the confusion matrix (actual rows, predicted columns in ham, spam, unknown order). The shipped model is refit on all samples.

The runs use different evaluation protocols. Similar templates may cross folds. No independent recent or Urdu/Roman Urdu dataset was tested. Treat results as suggestions. A ham result cannot verify a sender or URL.

## Development

Use Python 3.11 or 3.12. Run `python -m unittest -v` for API tests. Only for retraining, run `python -m pip install -r requirements.txt` then `python train.py` and restart the app. Replace python with python3 or py -3 as appropriate. Training overwrites model.json.gz and metrics.json.

GET /api/health returns {"status":"ok"}. POST /api/predict accepts application/json with {"message":"Meet after class?"} and returns a label of ham, spam or unknown (no matching features). Limit 2,000 characters and 32 KiB request body. This server binds to loopback for local use only.

