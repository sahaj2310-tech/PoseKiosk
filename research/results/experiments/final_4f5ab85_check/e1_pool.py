import json, sys
s = sys.argv[1]
for f in ['e1_covref_200.json','e1_covref2_200.json','e1_covref3_200.json']:
    d = json.load(open(s + '\\' + f))
    print('==', f)
    for mode in d:
        out = []
        for cond, ex in d[mode].items():
            if len(ex) < 18:
                continue
            m = sum(v[0] for v in ex.values())/len(ex)
            w = sum(v[1] for v in ex.values())/len(ex)
            out.append(f"{cond}={m:.4f}(w{w:.3f})")
        print(mode, ' '.join(out))
