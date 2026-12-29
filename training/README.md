# Teach the detector new objects

[Open the notebook in Google Colab](https://colab.research.google.com/github/chetannaik54/depot-yolo-app/blob/ccr-d2717054-w367q2/training/teach_model.ipynb) and follow its steps from top to bottom.

| File | Purpose |
|---|---|
| `objects.txt` | Objects of the model and the words the labelling AI looks for |
| `teach_model.ipynb` | Runs everything on a free online GPU, with your data in your own Google Drive |
| `review.html` | Correct the AI's boxes. Works offline; sends nothing anywhere |
| `server.sh` | The same steps on your own Linux server, or a Windows PC with Ubuntu (WSL), with an NVIDIA GPU, without Colab. Start with `bash training/server.sh check` |
| `video_test.py`, `lines.html` | Count objects in recorded clips across lines you draw, and compare with your own count |
| `auto.py` | Runs the whole process by itself: labels, waits for your review, trains, prepares the next photos, writes a report. `bash server.sh shortcut` puts it on the Windows desktop, `bash server.sh connect NAME/REPO` sends each report (numbers only) to a private repository |
| `tag_reader.py` | Read the printed tags on paper reels, with a check that weight = GSM x size x length |
| `stock_check.py` | Compare the tags with a stock list from Excel or an ERP: different, not in list, not seen, oldest first |
| `live.py`, `live.html` | Live cameras (RTSP): counts, alerts, camera health and truck loading, with a dashboard on the same computer. `live_rules.py` has the rules, `loading.py` the number plates and orders, `second_look.py` the optional second check of alerts |
| `part_used.html` | Estimate the paper left on a part-used reel from a photo of its end. Works offline |
| `speed_test.py` | Run on the server: which model and image size keeps up with your number of cameras |
| `pipeline.py` | The steps themselves: `prelabel` and `train` |

**Never put footage, labels or client names in this public repository.**

- Photos of one scene are never split between training and testing, because near-identical pictures would make the score look better than it is.
  At least three different places, videos or times are needed.
- The labelling AI's guesses are only a start: it has not been measured on warehouse footage. Unreviewed labels are never used.
- Another object group = a copy of this folder with its own `objects.txt` and its own Drive folder.
- Ultralytics YOLO is AGPL-3.0; closed-source commercial use needs their Enterprise licence.
