"""Synthetic fixtures for a frontend-only preview; no backend or model calls."""
from copy import deepcopy


PAPERS = [
    {"paper_id": "demo-hybrid", "title": "Hybrid Retrieval — Sample Paper", "year": 2026,
     "authors": ["Demo Author"], "abstract": "A synthetic example of hybrid retrieval with reranking.",
     "filename": "sample-hybrid.pdf"},
    {"paper_id": "demo-prompts", "title": "Prompt Tuning — Sample Notes", "year": 2026,
     "authors": ["Demo Author"], "abstract": "Synthetic notes used to demonstrate the paper library.",
     "filename": "sample-prompts.pdf"},
]
PASSAGE = ("The sample method combines BM25 and dense retrieval using reciprocal rank fusion, "
           "then reranks the top 20 passages. Evaluation uses a synthetic citation corpus. "
           "The example recall value is 0.72. These figures are synthetic preview data.")
CITATION = {"paper_id": "demo-hybrid", "title": PAPERS[0]["title"], "page": 3,
            "passage": PASSAGE, "source_type": "pdf"}


def library():
    return deepcopy(PAPERS)


def report(question):
    if "dataset" in question.lower() or "corpus" in question.lower():
        answer = "The sample evaluation uses a **synthetic citation corpus**, with an example recall of **0.72** [1]."
    elif "recall" in question.lower() or "metric" in question.lower():
        answer = "The sample paper reports **recall = 0.72** on its synthetic citation corpus [1]."
    else:
        answer = ("The sample method combines **BM25** and **dense retrieval**, merges their rankings with "
                  "**reciprocal rank fusion**, then reranks the top **20 passages** before generating an answer [1].")
    return {"answer": answer, "confidence": "demo", "iterations": 1,
            "plan": ["Find the retrieval method", "Locate the evaluation evidence"],
            "plan_rationale": "Example plan for the frontend preview.",
            "verification": "Synthetic evidence for preview only; no research evaluation was performed.",
            "citations": [deepcopy(CITATION)]}


def conversations():
    messages = []
    for question in ("Summarize the retrieval method in this paper.", "What dataset did they use?"):
        result = report(question)
        messages.extend([{"role": "user", "content": question},
                         {"role": "assistant", "content": result["answer"], "report": result}])
    return {"preview-notes": {"title": "Prompt tuning overview", "messages": []},
            "preview-retrieval": {"title": "Hybrid retrieval: method and evaluation", "messages": messages}}


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def post(path, **kwargs):
    payload = kwargs.get("json", {})
    if path == "/ask":
        result = report(payload["question"])
        result["session_id"] = payload["session_id"]
        return Response(result)
    if path == "/search":
        return Response({"results": [{"chunk": {**CITATION, "text": PASSAGE}, "score": 0.93}]})
    raise ValueError(f"Unsupported preview action: {path}")
