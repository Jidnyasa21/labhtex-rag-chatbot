"""Repeatable before/after evaluation. Ground truth is fixed in cases.json."""
import argparse,csv,json,time
from pathlib import Path
from rag import Rag,ROOT

def evaluate(rag, out=ROOT/"results"):
    cases=json.loads((ROOT/"cases.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for mode in ("baseline","decomposed"):
        for c in cases:
            t=time.perf_counter()
            a=rag.answer(c["q"],mode)
            elapsed=round(time.perf_counter()-t,3)
            found={f'{x["file"]}::{x["location"]}' for x in a["citations"]}
            gold=set(c["gold"])
            facts=all(x.lower() in a["answer"].lower() for x in c["expect"])
            passed=(a["abstained"] if not gold else
                    not a["abstained"] and facts and found==gold)
            rec=None if not gold else len(gold & set(a["retrieved"]))/len(gold)
            rows.append(dict(mode=mode,id=c["id"],kind=c["kind"],question=c["q"],
              expected=c["expect"],expected_sources=sorted(gold),passed=passed,evidence_coverage_top3_per_query=rec,
              seconds=elapsed,**{k:v for k,v in a.items() if k!="mode"}))
            print(f"{mode:8} {c['id']} {'PASS' if passed else 'FAIL'} ; picked {a['selector_output']!r} ; {elapsed:.2f}s",flush=True)
    (out/"evaluation.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    with (out/"evaluation.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    for mode in ("baseline","decomposed"):
        rs=[x for x in rows if x["mode"]==mode]
        print(f"{mode}: {sum(x['passed'] for x in rs)}/{len(rs)} passed")
    return rows

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=ROOT/"results")
    args=cli.parse_args()
    evaluate(Rag(),args.out)
