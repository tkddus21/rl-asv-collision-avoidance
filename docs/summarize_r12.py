import json, glob, sys, re, numpy as np
d = sys.argv[1]
KINDS = ["head_on", "crossing_starboard", "crossing_port", "overtaking"]
rows = {}
for f in sorted(glob.glob(f"{d}/*_s?.json")):
    m = re.search(r"(dqn|a2c)_.*_(avoid|lockavoid|bigpen)_600k_s(\d)", f)
    algo = "DQN" if m.group(1) == "dqn" else "A2C-D"
    j = json.load(open(f))
    g = lambda k, key, pol="model": j[f"{k}|{pol}"][key]
    rows[(algo, m.group(2), int(m.group(3)))] = dict(
        succ=np.mean([g(k, "success") for k in KINDS]), coll=np.mean([g(k, "collision") for k in KINDS]),
        grd=np.mean([g(k, "grounded") for k in KINDS]),
        ho=g("head_on", "c_port_side"), ast=g("crossing_starboard", "c_astern"),
        thr0=np.mean([g(k, "thr0_enc") for k in KINDS]),
        lock=np.mean([g(k, "lock_on_share") for k in KINDS[:3]]), exc=np.mean([g(k, "lock_exc_share") for k in KINDS[:3]]),
        ho_s=g("head_on", "success"), ho_c=g("head_on", "collision"), cs_s=g("crossing_starboard", "success"), cs_c=g("crossing_starboard", "collision"),
        cp_s=g("crossing_port", "success"), cp_c=g("crossing_port", "collision"), ov_s=g("overtaking", "success"), ov_c=g("overtaking", "collision"))
print("| 알고리즘 | 설정 | 시드 | 성공 | 충돌 | 좌초 | 마주침 좌현쪽 | 횡단 뒤쪽 | 정지(조우) | 제한 켜진 비율 | 예외 비율 |")
print("|" + "---|" * 11)
for (a, v, s), r in sorted(rows.items()):
    print(f"| {a} | {v} | {s} | {r['succ']:.0%} | {r['coll']:.0%} | {r['grd']:.0%} | {r['ho']:.0%} | {r['ast']:.0%} | {r['thr0']:.0%} | {r['lock']:.1%} | {r['exc']:.1%} |")
print("\n상황별 성공/충돌 (평균 3시드)")
for a in ("DQN", "A2C-D"):
    for v in ("avoid", "lockavoid", "bigpen"):
        rs = [r for (aa, vv, s), r in rows.items() if aa == a and vv == v]
        if rs:
            print(a, v, " ".join(f"{k}:{np.mean([r[x+'_s'] for r in rs]):.0%}/{np.mean([r[x+'_c'] for r in rs]):.0%}" for k, x in zip(["마주침", "우현횡단", "좌현횡단", "추월"], ["ho", "cs", "cp", "ov"])))
