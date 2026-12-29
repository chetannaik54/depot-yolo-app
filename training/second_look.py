"""A second opinion on alerts from a small vision model that runs on this computer (through Ollama).

It only adds a remark. An alert is never hidden or deleted, because the second model makes mistakes too.
"""
import base64
import json
import urllib.request

URL = "http://127.0.0.1:11434"
ASK = {
    "RESTRICTED_ALERT": "Is there at least one real person in this picture?",
    "FORKLIFT_NEAR": "Is there a person on foot (not the driver) close to a forklift in this picture?",
    "BLOCKED_ALERT": "Is there an object standing in the area outlined in yellow in this picture?",
}


def ask(picture, kind, detail, model, url=URL, timeout=120):
    """("agrees" / "doubts" / "unsure", one sentence)"""
    prompt = (f"This is a picture from a warehouse camera. A detector drew the boxes and labels and reported: {detail}. "
              f"The detector is sometimes wrong, so judge only what you see. {ASK[kind]} "
              "Answer 'no' if what was reported is clearly not in the picture. Answer 'unsure' only if it is too dark, small or hidden to tell. Give the reason in one short sentence.")
    schema = {"type": "object", "properties": {"reason": {"type": "string"}, "answer": {"type": "string", "enum": ["yes", "no", "unsure"]}}, "required": ["reason", "answer"]}
    body = {"model": model, "stream": False, "think": False, "format": schema, "options": {"temperature": 0, "num_predict": 300, "num_ctx": 4096}, "keep_alive": "10m",
            "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(picture).decode()]}]}
    req = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))            # this computer, never through a proxy
    with opener.open(req, timeout=timeout) as r:
        answer = json.loads(json.load(r)["message"]["content"])
    return {"yes": "agrees", "no": "doubts"}.get(answer["answer"], "unsure"), str(answer["reason"])[:300]
