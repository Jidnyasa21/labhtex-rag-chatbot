"""Local, evidence-constrained RAG. No API key or data upload is needed."""
from dataclasses import dataclass, asdict
from pathlib import Path
import json, re, threading
import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForQuestionAnswering, AutoTokenizer, GenerationConfig

ROOT = Path(__file__).resolve().parent
EMBED = "sentence-transformers/all-MiniLM-L6-v2"
LLM = "Qwen/Qwen2.5-0.5B-Instruct"
ABSTAIN = "The knowledge base does not contain enough information to answer this question."
EMBED_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
LLM_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
QA = "deepset/roberta-base-squad2"
QA_REV = "adc3b06f79f797d1c575d5479d6f5efe54a9e3b4"
MIN_SPAN_MARGIN = -0.5
COORDINATED = re.compile(
    r",?\s+and\s+(?=(?:what|which|where|who|when|why|how|can|does|do|is|are|must|should)\b)",
    re.IGNORECASE,
)

def subquestions(q):
    """Split only explicit coordinated interrogatives; do not split a noun list."""
    parts = COORDINATED.split(q)
    return [x.rstrip(" ?") + "?" for x in parts] if 1 < len(parts) <= 3 else [q]

@dataclass(frozen=True)
class Chunk:
    file: str
    location: str
    text: str
    @property
    def source(self):
        return f"{self.file}::{self.location}"

def windows(text, size=100, overlap=20):
    words = text.split()
    if not words:
        return
    for start in range(0, len(words), size-overlap):
        yield " ".join(words[start:start+size])
        if start+size >= len(words):
            break

def load_chunks(folder):
    out = []
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            sections = [(f"Page {i}", page.extract_text() or "")
                        for i, page in enumerate(PdfReader(p).pages, 1)]
        elif p.suffix.lower() in {".txt",".md"}:
            raw = p.read_text(encoding="utf-8")
            parts = re.split(r"(?m)^#{1,6}\s+(.+?)\s*$", raw)
            sections = [("Document start",parts[0])] + list(zip(parts[1::2],parts[2::2]))
        else:
            continue
        for label, body in sections:
            for i, text in enumerate(windows(body)):
                loc = label if i == 0 else f"{label} / chunk {i+1}"
                out.append(Chunk(p.name, loc, text))
    if not out:
        raise ValueError("No readable text chunks. Use text PDFs or UTF-8 TXT/MD.")
    return out

class Rag:
    def __init__(self, folder=ROOT/"data"):
        torch.set_num_threads(4)
        self.chunks = load_chunks(folder)
        self.lock = threading.Lock()
        self.etok = AutoTokenizer.from_pretrained(EMBED,revision=EMBED_REV)
        self.emodel = AutoModel.from_pretrained(EMBED,revision=EMBED_REV).eval()
        texts = [c.location + ". " + c.text for c in self.chunks]
        self.vectors = self.embed(texts)
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)
        self.qtok = AutoTokenizer.from_pretrained(QA,revision=QA_REV)
        self.qmodel = AutoModelForQuestionAnswering.from_pretrained(QA,revision=QA_REV).eval()
        self.tok = AutoTokenizer.from_pretrained(LLM,revision=LLM_REV)
        self.model = AutoModelForCausalLM.from_pretrained(LLM,revision=LLM_REV,torch_dtype="auto").eval()

    @torch.inference_mode()
    def embed(self,texts):
        out = []
        for i in range(0,len(texts),32):
            tokens = self.etok(texts[i:i+32], padding=True, truncation=True, max_length=256,
                               return_tensors="pt")
            mask = tokens["attention_mask"].unsqueeze(-1)
            x = self.emodel(**tokens).last_hidden_state
            pooled = (x*mask).sum(1) / mask.sum(1).clamp(min=1)
            out.append(torch.nn.functional.normalize(pooled,dim=1).cpu().numpy())
        return np.ascontiguousarray(np.vstack(out), dtype=np.float32)

    def rank(self,q,k=3):
        _, idx = self.index.search(self.embed([q]),min(len(self.chunks),k))
        return idx[0].tolist()

    @torch.inference_mode()
    def verify_spans(self,question,evidence):
        texts = [c.text for c in evidence]
        enc = self.qtok([question]*len(texts),texts,return_tensors="pt",padding=True,
                       truncation="only_second",max_length=512,return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping").tolist()
        sequences = [enc.sequence_ids(i) for i in range(len(texts))]
        result = self.qmodel(**enc)
        scored = []
        for i,text in enumerate(texts):
            ss,es = result.start_logits[i].tolist(),result.end_logits[i].tolist()
            # SQuAD 2.0 model uses the first token as its unanswerable score.
            null = ss[0]+es[0]
            cand = [j for j,seq in enumerate(sequences[i]) if seq==1 and offsets[i][j][1]>0]
            if not cand:
                continue
            a,b = max(((a,b) for a in cand for b in cand if 0 <= b-a < 30),
                      key=lambda ab:ss[ab[0]]+es[ab[1]])
            score = ss[a]+es[b]-null
            left,right = offsets[i][a][0],offsets[i][b][1]
            scored.append((score,i,left,right))
        return sorted(scored,key=lambda x:(-x[0],x[1]))

    @torch.inference_mode()
    def compose(self,question,chunk,left,right):
        # Keep full sentences around the extracted span to preserve qualifiers.
        ends = [m.start() for m in re.finditer(r"(?<=[.!?])\s+",chunk.text)]
        starts = [0]+[m.end() for m in re.finditer(r"(?<=[.!?])\s+",chunk.text)]
        start = max(x for x in starts if x<=left)
        end = min((x for x in ends if x>=right),default=len(chunk.text))
        excerpt = chunk.text[start:end].strip()
        messages = [
          {"role":"system","content":(
            "You answer using only the evidence. Copy the shortest complete sentence or sentences "
            "that answer the question word for word. Do not add explanations or facts.")},
          {"role":"user","content":f"Question: {question}\nEvidence: {excerpt}"}
        ]
        tokens = self.tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                             return_tensors="pt")
        cfg = GenerationConfig(max_new_tokens=58,do_sample=False,
                               eos_token_id=self.model.generation_config.eos_token_id,
                               pad_token_id=self.tok.eos_token_id)
        out = self.model.generate(tokens,attention_mask=torch.ones_like(tokens),generation_config=cfg)
        proposed = self.tok.decode(out[0,tokens.shape[-1]:],skip_special_tokens=True).strip().strip('"')
        answer_sents = re.split(r"(?<=[.!?])\s+",excerpt)
        allowed = {excerpt,*answer_sents}
        span = chunk.text[left:right].strip().casefold()
        if proposed in allowed and span in proposed.casefold():
            return proposed,"validated model quote"
        return excerpt,"verified excerpt fallback"

    def answer(self,q,mode="decomposed"):
        q = q.strip()
        if not q or len(q) > 500:
            raise ValueError("Enter a question between 1 and 500 characters.")
        if mode not in {"baseline","decomposed"}:
            raise ValueError("mode must be baseline or decomposed")
        queries = [q] if mode == "baseline" else subquestions(q)
        cited, retrieved, trace, answers = [], [], [], []
        missing = False
        with self.lock:
            for query in queries:
                evidence = [self.chunks[i] for i in self.rank(query)]
                retrieved.extend(c.source for c in evidence)
                matches = self.verify_spans(query,evidence)
                if not matches or matches[0][0] < MIN_SPAN_MARGIN:
                    missing = True
                    trace.append({"query":query,"selected":"NONE",
                                  "span_margin":round(matches[0][0],3) if matches else None})
                    continue
                margin,i,left,right = matches[0]
                c = evidence[i]
                answer, path = self.compose(query,c,left,right)
                if c not in cited:
                    cited.append(c)
                if answer not in answers:
                    answers.append(answer)
                trace.append({"query":query,"selected":c.source,
                              "span_margin":round(margin,3),"generation":path})
        if missing:
            cited,answers = [],[]
        return {"answer":"\n".join(answers) if answers else ABSTAIN,
                "abstained":not cited,
                "citations":[asdict(c) for c in cited],
                "retrieved":list(dict.fromkeys(retrieved)),
                "selector_output":" | ".join(t["selected"] for t in trace),
                "trace":trace,"mode":mode}
