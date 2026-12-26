"""Local source lookup. Read-only by default. Run with --build to regenerate the two CSVs."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import io
import json
import re
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CORPUS = BASE / "knowledge_base" / "corpus"
ADD = [
  {
    "doc_id": "BET_032R",
    "company": "Betterment",
    "title_cn": "Betterment LLC，SEC Form ADV Part 1，CRD 149117，2026-12-08 修订",
    "version_note": "替代 BET_032；来自 SEC IAPD 官网",
    "source_url": "https://reports.adviserinfo.sec.gov/reports/ADV/149117/PDF/149117.pdf",
    "sha256": "3bc1f584debe9d1c5272b165563c89709148ff0b37be5d338ac12d3f9de49f3d",
    "local_path": "05_原文复核与补充/Betterment_Form_ADV_Part_1_CRD149117_20261208.pdf",
    "pages": 29,
    "format": "pdf",
    "fetched_at": "2026-12-23 13:57:32 UTC"
  },
  {
    "doc_id": "REF_007",
    "company": "Reference",
    "title_cn": "智能投顾的前景与隐忧，CESifo 6907，2018 年 2 月工作论文",
    "version_note": "关联 REF_003；工作论文与 RFS 刊版分列",
    "source_url": "https://www.ifo.de/DocDL/cesifo1_wp6907.pdf",
    "sha256": "c3405247a32d45704c960e99484d30a31444f030843cca8ce1d0e41f8f852097",
    "local_path": "05_原文复核与补充/智能投顾的前景与隐忧_CESifo_6907_201802.pdf",
    "pages": 46,
    "format": "pdf",
    "fetched_at": "2026-12-23 13:57:32 UTC"
  },
  {
    "doc_id": "REF_008",
    "company": "Reference",
    "title_cn": "工资短期储蓄自动化，英国四项实验，2025-04-09 作者修订稿",
    "version_note": "关联 REF_005；Choi 作者页全文与 NBER 网页摘要分列",
    "source_url": "https://spinup-000d1a-wp-offload-media.s3.amazonaws.com/faculty/wp-content/uploads/sites/27/2022/07/Automating-short-term-payroll-savings-2022.07.29.pdf",
    "sha256": "1917fea68ca65200e9257ececa460d12afa16643a51e945251bc566d6d3ab34c",
    "local_path": "05_原文复核与补充/工资短期储蓄自动化_英国四项实验_作者稿_20250409.pdf",
    "pages": 74,
    "format": "pdf",
    "fetched_at": "2026-12-23 13:57:48 UTC"
  }
]
SUPPLEMENT_HASH = "ea4d41706c95e621dc662c0d86207cc2ea426ae99f2f120ffb7e8fd9fa2b66c0"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def inputs():
    with (BASE / "MANIFEST.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    original = {x["local_path"]: x for x in manifest if x["status"] == "OK"}
    docs = {x["doc_id"]: x for x in jsonl(CORPUS / "documents.jsonl")}
    check(len(docs) == len(original) == 180, "原库版本已有变化，请重新核对")
    check("BENCHMARK FINANCIAL SERVICES, INC." in docs["BET_032"]["full_text"][:500],
          "原库 BET_032 已更新，须重新判断是否排除")
    pages = defaultdict(dict)
    for row in jsonl(CORPUS / "pdf_pages.jsonl"):
        pages[row["doc_id"]][row["page_num"]] = row["text"]
    extra = HERE / "补充页文.jsonl"
    check(sha(extra) == SUPPLEMENT_HASH, "补充页文变动")
    for item in ADD:
        docs[item["doc_id"]] = item.copy()
    for row in jsonl(extra):
        k,n = row["doc_id"],row["page_num"]
        check(not pages[k].get(n), f"文本覆盖 {k} {n}")
        pages[k][n] = row["text"]
    # Keep the original documents.jsonl coordinates for AC_017. Its two scanned pages
    # use separate page-local coordinates in the supplement.
    for k,doc in docs.items():
        path = BASE / doc["local_path"]
        check(sha(path) == doc["sha256"], "原件校验不符 "+k)
        old = original.get(doc["local_path"])
        if old:
            check(old["sha256"] == doc["sha256"], "清单哈希不符 "+k)
        if doc["format"] == "pdf":
            check(sorted(pages[k]) == list(range(1,doc["pages"]+1)), "页码不连续 "+k)
            if k != "BET_032":
                check(all(t.strip() for t in pages[k].values()), "发现没有页文的 PDF "+k)
            continue
        txtpath = old["raw_path"] if doc["format"] == "htm+md" else doc["local_path"]
        content = (BASE / txtpath).read_text(encoding="utf-8-sig")
        offset = content.find(doc["full_text"])
        check(offset >= 0, "正文与落盘文本不符 "+k)
        doc["text_path"],doc["offset"] = txtpath,offset
        pages[k][0] = content
    return docs,pages


def normalize(s):
    return " ".join(s.split())


def locate(txt, chunk, guess):
    # Most differences concern whitespace. Keep the exact source range and re-check it.
    if txt[guess:guess+len(chunk)] == chunk and guess >= 0:
        return guess,guess+len(chunk),"原位"
    def matches():
        start = 0
        while True:
            at = txt.find(chunk, start)
            if at < 0:
                return
            yield at,at+len(chunk)
            start = at + 1
    choices = list(matches())
    reason = "修正位置"
    if not choices:
        reason = "空白归一"
        pattern = r"\s+".join(re.escape(w) for w in chunk.split())
        check(pattern,"存在空片段")
        choices = [m.span() for m in re.finditer(pattern,txt)]
    check(choices,"找不到原文 "+chunk[:45])
    a,b = min(choices,key=lambda pair:abs(pair[0]-guess))
    check(normalize(txt[a:b]) == normalize(chunk), "回读不符")
    if len(choices)>1:
        reason += "，多处同文取最近"
    return a,b,reason


def csv_bytes(rows):
    f = io.StringIO(newline="")
    writer = csv.writer(f,lineterminator="\n")
    writer.writerows(rows)
    return f.getvalue().encode("utf-8-sig")


def audit(docs,pages,write):
    source = [["doc_id","公司","题名","版本说明","格式","PDF页数","原始文件_相对资料库","定位文件_相对资料库","来源","归档时间","原件SHA256"]]
    refs = [["chunk_id","doc_id","原全文起点","原全文终点","原文档全文校正起点","原文档全文校正终点",
             "PDF页码","文本行号","页内或文件起点","页内或文件终点","定位方式"]]
    for k,d in docs.items():
        if k == "BET_032":
            continue
        role=d.get("version_note","沿用原库")
        if k=="AC_017":role="第2至3页有额外 OCR，只用于定位"
        if k in ("REF_003","REF_004","REF_005"):role="元数据及摘要，勿作全文"
        source.append([k,d["company"],d["title_cn"],role,d["format"],d.get("pages") or "",
            d["local_path"],d.get("text_path",d["local_path"]),d["source_url"],d["fetched_at"],d["sha256"]])
    issues=excluded=0
    counts=Counter()
    for c in jsonl(CORPUS / "chunks.jsonl"):
        k,n,s = c["doc_id"],c["page_num"] or 0,c["text"]
        old_a,old_b = c["char_start"],c["char_end"]
        full = docs[k]["full_text"]
        issues += full[old_a:old_b] != s
        if k=="BET_032":
            excluded+=1
            continue
        unit = pages[k][n]
        if n:
            marker = f"[Page {n}]\n"
            start = full.index(marker+unit)+len(marker)
            a,b,how = locate(unit,s,old_a-start)
            new_a,new_b = start+a,start+b
        else:
            new_a,new_b,how = locate(full,s,old_a)
            a,b = new_a+docs[k]["offset"],new_b+docs[k]["offset"]
        counts[how]+=1
        check(normalize(full[new_a:new_b]) == normalize(unit[a:b]) == normalize(s), c["chunk_id"])
        refs.append([c["chunk_id"],k,old_a,old_b,new_a,new_b,n or "",
                     "" if n else unit.count("\n",0,a)+1,a,b,how])
    for p in jsonl(HERE/"补充页文.jsonl"):
        k,n = p["doc_id"],p["page_num"]
        refs.append([f"{k}_ADD_P{n:04}",k,"","","","",n,"",0,len(p["text"]),p["method"]])
    check(len(set(row[0] for row in refs))==len(refs), "重复定位编号")
    check({r[1] for r in refs[1:]} == {r[0] for r in source[1:]}, "目录与片段范围不一致")
    check((len(source)-1,excluded,len(refs)-1)==(182,44,9486),"底库已变化")
    for fn, rows in (("有效资料清单.csv",source),("片段定位校正.csv",refs)):
        path = HERE / fn
        body = csv_bytes(rows)
        if write:
            path.write_bytes(body)
        check(path.read_bytes().replace(b"\r\n",b"\n")==body, "索引已过期 "+fn)
    print(f"原库共 {len(docs)-len(ADD)} 份，原坐标回读差异 {issues}，排除 {excluded} 个错档片段")
    print(dict(counts))
    print("有效检索范围",len(source)-1,"份，PDF",sum(r[4]=="pdf" for r in source),"份",
          sum(r[5] or 0 for r in source[1:]),"页，定位记录",len(refs)-1)


def search(docs,pages,term,company,limit,only):
    pattern = re.compile(r"\s+".join(re.escape(w) for w in term.split()),re.I)
    hits=0
    for k,d in docs.items():
        if k=="BET_032" or (only and k!=only) or (company and d["company"].casefold()!=company.casefold()):
            continue
        for n,body in sorted(pages[k].items()):
            for m in pattern.finditer(body):
                where=f"PDF 第 {n} 页" if n else f"第 {body.count(chr(10),0,m.start())+1} 行"
                if k=="AC_017" and n in (2,3):
                    where+="（OCR，按原件核对）"
                print(f"{k}  {where}  {d['title_cn']}")
                print(normalize(body[max(0,m.start()-78):m.end()+110]))
                print(BASE / d.get("text_path",d["local_path"]))
                print()
                hits+=1
                if hits>=limit:
                    return
    if hits==0:
        print("本次未检出此短语。")


if __name__ == "__main__":
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="从档案原文查证，不搜索中文产品概述和推测性规则。")
    parser.add_argument("term",nargs="?",help="英文或中文短语，忽略大小写，允许跨行空白")
    parser.add_argument("--company",choices=["Wealthfront","Betterment","Acorns","Reference"])
    parser.add_argument("--id",help="只查一个文档，如 BET_032R")
    parser.add_argument("--limit",type=int,default=6)
    parser.add_argument("--build",action="store_true",help="重建本文件所在目录的两份 CSV，原资料库始终只读")
    args=parser.parse_args()
    records,units=inputs()
    if not args.term or args.build:
        audit(records,units,args.build)
    if args.term and args.term.strip():
        if args.id=="BET_032":
            parser.error("BET_032 属于另一家公司，Betterment 请使用 BET_032R")
        search(records,units,args.term,args.company,args.limit,args.id)
