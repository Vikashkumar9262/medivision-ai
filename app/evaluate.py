"""Evaluate user-labeled PDF page retrieval; no clinical validation claim."""
import argparse,json,math
from . import library

def metrics(ranked, relevant, k=4):
    ranked=list(dict.fromkeys(ranked))[:k]; relevant=set(relevant)
    if not relevant or k<1: raise ValueError('Provide relevant pages and positive k')
    hits=[int(x in relevant) for x in ranked]
    ideal=sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
    return {'precision_at_k':sum(hits)/k,'recall_at_k':sum(hits)/len(relevant),
        'reciprocal_rank':next((1/(i+1) for i,h in enumerate(hits) if h),0),
        'ndcg_at_k':sum(h/math.log2(i+2) for i,h in enumerate(hits))/ideal}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('labels');p.add_argument('--k',type=int,default=4);a=p.parse_args()
    rows=json.loads(open(a.labels,encoding='utf-8').read()); results=[]
    for row in rows:
        notes,_=library.search(row['query'],a.k,doc_id=row['doc_id'])
        m=metrics([n['page'] for n in notes],row['relevant_pages'],a.k);results.append(m)
        print(row['query'],m)
    if results: print('Mean:',{k:sum(r[k] for r in results)/len(results) for k in results[0]})
if __name__=='__main__':main()
