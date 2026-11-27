import json,sys
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
ok=True
for m in a:
    same=[x["ids"]==y["ids"] and x["text"]==y["text"] for x,y in zip(a[m],b[m])]
    print(m,"identical",sum(same),"/",len(same)); ok&=all(same)
print("PARITY_PASS" if ok else "PARITY_FAIL")
