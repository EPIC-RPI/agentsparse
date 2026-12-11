"""Card-free check of an l1b job file (card/l1b_call.py) against the packed kernel and the link's
connectivity: every kernel argument of the .xo's kernel.xml is given exactly once (buffers as
[buffers.*], scalars under [scalars]), nothing else is given, every buffer argument has an sp=
line in link.ini, and the images' MANIFEST hbm fields equal those sp lines (map m2).
    python card/l1b_check_job.py JOB.toml KERNEL.xo LINK.ini MANIFEST.json   (no card; a script run)"""
import json, re, sys, tomllib, zipfile
job = tomllib.load(open(sys.argv[1], "rb"))
z = zipfile.ZipFile(sys.argv[2])
xml = z.read([n for n in z.namelist() if n.endswith("kernel.xml")][0]).decode()
args = re.findall(r'<arg name="([^"]+)" addressQualifier="(\d)"', xml)
bufs = [a for a, q in args if q == "1"]; scal = [a for a, q in args if q == "0"]
jb, js = list(job.get("buffers", {})), list(job.get("scalars", {}))
sp = dict(re.findall(r"sp=dk_top_1\.(\w+):(HBM\[\d+\])", open(sys.argv[3]).read()))
man = json.load(open(sys.argv[4]))
mh = {f["argument"]: f["hbm"] for f in man["files"] if f.get("argument")}
bad = []
if sorted(jb) != sorted(bufs): bad.append(f"buffers: job {sorted(set(jb) ^ set(bufs))} differ")
if sorted(js) != sorted(scal): bad.append(f"scalars: job vs kernel differ in {sorted(set(js) ^ set(scal))}")
if set(bufs) != set(sp): bad.append(f"link.ini sp lines differ: {sorted(set(bufs) ^ set(sp))}")
diff = {k: (mh.get(k), sp.get(k)) for k in bufs if mh.get(k) != sp.get(k)}
if diff: bad.append(f"MANIFEST hbm vs link.ini: {diff}")
print(f"kernel: {len(bufs)} buffers, {len(scal)} scalars; job: {len(jb)} buffers, {len(js)} scalars")
print("map:", ", ".join(f"{k}:{sp[k]}" for k in ("w_0", "w_13", "w_14", "w_21", "sba", "sbb", "kv_0", "kv_7")))
print("\n".join(bad) if bad else "JOB OK: every argument once, every buffer bound as the images were packed")
sys.exit(1 if bad else 0)
