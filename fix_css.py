p = r"c:\Users\HP\Eco_sort\frontend\style.css"
lines = open(p, encoding="utf-8").readlines()
out = [ln for ln in lines if ln.rstrip("\n") != "  transform: translate(-50%, -50%);"]
open(p, "w", encoding="utf-8").writelines(out)
print("removed transform lines:", len(lines) - len(out))