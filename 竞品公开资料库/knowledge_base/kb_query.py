#!/usr/bin/env python3
"""Zero-dependency CLI & Python SDK to query the Robo-Advisor Machine-Readable Knowledge Base V2 (SQLite FTS5 + Ontology + FSMs + Matrix)."""
import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).parent / "db" / "robo_advisor_kb.sqlite"


class RoboAdvisorKB:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

    def close(self):
        self.conn.close()

    def stats(self) -> Dict[str, Any]:
        counts = {}
        tables = [
            "documents", "pdf_pages", "chunks", "extracted_tables",
            "product_rules", "financial_metrics",
            "architecture_systems", "architecture_layers", "architecture_nodes", "architecture_edges",
            "state_machines", "state_transitions", "subsystem_matrix", "operating_models",
        ]
        for tbl in tables:
            counts[tbl] = self.conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        summary = [dict(r) for r in self.conn.execute("SELECT * FROM v_corpus_summary").fetchall()]
        matrix_summary = [dict(r) for r in self.conn.execute("SELECT * FROM v_matrix_status_summary").fetchall()]
        return {
            "db_path": str(self.db_path),
            "counts": counts,
            "by_company_category": summary,
            "matrix_status_summary": matrix_summary,
        }

    def search_chunks(self, query: str, company: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        """BM25 full-text search across all 180 documents & 1,226 PDF pages (with automatic substring fallback for CJK/symbols)."""
        params: List[Any] = [query]
        where_comp = ""
        if company:
            where_comp = " AND c.company = ?"
            params.append(company)
        params.append(limit)
        sql = f"""
            SELECT c.chunk_id, c.doc_id, c.company, c.category, c.title_cn,
                   c.section_path, c.page_num, c.local_path, c.source_url,
                   bm25(chunks_fts) AS rank,
                   snippet(chunks_fts, 6, '【', '】', '...', 24) AS snippet
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
            WHERE chunks_fts MATCH ? {where_comp}
            ORDER BY rank
            LIMIT ?
        """
        try:
            rows = [dict(r) for r in self.conn.execute(sql, params).fetchall()]
        except sqlite3.OperationalError:
            rows = []
        if not rows:
            like_params: List[Any] = [f"%{query}%"]
            like_comp = ""
            if company:
                like_comp = " AND company = ?"
                like_params.append(company)
            like_params.append(limit)
            rows = [
                dict(r)
                for r in self.conn.execute(
                    f"""SELECT chunk_id, doc_id, company, category, title_cn, section_path,
                               page_num, local_path, source_url, 0.0 AS rank,
                               substr(text, max(1, instr(lower(text), lower(?)) - 80), 260) AS snippet
                        FROM chunks
                        WHERE text LIKE ? {like_comp}
                        LIMIT ?""",
                    [query] + like_params,
                ).fetchall()
            ]
        return rows

    def query_rules(self, company: Optional[str] = None, domain: Optional[str] = None) -> List[Dict[str, Any]]:
        clauses, params = [], []
        if company:
            clauses.append("company = ?")
            params.append(company)
        if domain:
            clauses.append("domain = ?")
            params.append(domain)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.conn.execute(f"SELECT * FROM product_rules {where} ORDER BY company, domain, rule_id", params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["parameters"] = json.loads(d.pop("parameters_json"))
            d["guardrails"] = json.loads(d.pop("guardrails_json"))
            d["failure_modes"] = json.loads(d.pop("failure_modes_json"))
            out.append(d)
        return out

    def query_architecture(self, system_id: str) -> Dict[str, Any]:
        sys_row = self.conn.execute("SELECT * FROM architecture_systems WHERE system_id=?", (system_id,)).fetchone()
        sys_meta = dict(sys_row) if sys_row else {"system_id": system_id}
        if "legal_entities_json" in sys_meta:
            sys_meta["legal_entities"] = json.loads(sys_meta.pop("legal_entities_json"))
        layers = [dict(r) for r in self.conn.execute("SELECT * FROM architecture_layers WHERE system_id=? ORDER BY layer_order", (system_id,)).fetchall()]
        nodes = []
        for r in self.conn.execute("SELECT * FROM architecture_nodes WHERE system_id=?", (system_id,)).fetchall():
            d = dict(r)
            d["specs"] = json.loads(d.pop("specs_json"))
            d["risks_or_limits"] = json.loads(d.pop("risks_json"))
            d["source_paths"] = json.loads(d.pop("source_paths_json"))
            nodes.append(d)
        edges = [dict(r) for r in self.conn.execute("SELECT * FROM architecture_edges WHERE system_id=?", (system_id,)).fetchall()]
        return {**sys_meta, "layers": layers, "nodes": nodes, "edges": edges}

    def query_fsm(self, fsm_id: Optional[str] = None, company: Optional[str] = None) -> List[Dict[str, Any]]:
        clauses, params = [], []
        if fsm_id:
            clauses.append("fsm_id = ?")
            params.append(fsm_id)
        if company:
            clauses.append("company = ?")
            params.append(company)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.conn.execute(f"SELECT * FROM state_machines {where} ORDER BY fsm_id", params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["terminal_states"] = json.loads(d.pop("terminal_states_json"))
            d["states"] = json.loads(d.pop("states_json"))
            d["invariants"] = json.loads(d.pop("invariants_json"))
            d["source_paths"] = json.loads(d.pop("source_paths_json"))
            d["transitions"] = [
                dict(t)
                for t in self.conn.execute(
                    "SELECT from_state, to_state, event, guard_expr AS guard, action_desc AS action, latency FROM state_transitions WHERE fsm_id=? ORDER BY transition_id",
                    (d["fsm_id"],),
                ).fetchall()
            ]
            out.append(d)
        return out

    def query_matrix(self, system_id: Optional[str] = None, dim_id: Optional[str] = None, status: Optional[str] = None) -> List[Dict[str, Any]]:
        clauses, params = [], []
        if system_id:
            clauses.append("system_id = ?")
            params.append(system_id)
        if dim_id:
            clauses.append("dim_id = ?")
            params.append(dim_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.conn.execute(f"SELECT * FROM subsystem_matrix {where} ORDER BY dim_order, system_id", params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["key_parameters"] = json.loads(d.pop("key_parameters_json"))
            d["limits_or_blindspots"] = json.loads(d.pop("limits_or_blindspots_json"))
            d["source_paths"] = json.loads(d.pop("source_paths_json"))
            out.append(d)
        return out

    def query_metrics(self, company: Optional[str] = None) -> List[Dict[str, Any]]:
        if company:
            rows = self.conn.execute("SELECT * FROM financial_metrics WHERE company=? ORDER BY metric_id", (company,)).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM financial_metrics ORDER BY company, metric_id").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["extra"] = json.loads(d.pop("extra_json") or "{}")
            out.append(d)
        return out

    def query_tables(self, company: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        if company:
            rows = self.conn.execute("SELECT * FROM extracted_tables WHERE company=? LIMIT ?", (company, limit)).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM extracted_tables LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["headers"] = json.loads(d.pop("headers_json"))
            d["rows"] = json.loads(d.pop("rows_json"))
            out.append(d)
        return out

    def query_operating_model(self, company_id: Optional[str] = None, pillar: Optional[str] = None) -> List[Dict[str, Any]]:
        if company_id:
            rows = self.conn.execute("SELECT * FROM operating_models WHERE company_id=?", (company_id,)).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM operating_models ORDER BY company_id").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            full = {
                "company_id": d["company_id"],
                "company_name": d["company_name"],
                "runtime_architecture": json.loads(d["runtime_architecture_json"]),
                "runtime_logic": json.loads(d["runtime_logic_json"]),
                "service_audience": json.loads(d["service_audience_json"]),
                "product_forms": json.loads(d["product_forms_json"]),
                "source_paths": json.loads(d["source_paths_json"]),
            }
            if pillar:
                out.append({"company_id": full["company_id"], "company_name": full["company_name"], pillar: full[pillar], "source_paths": full["source_paths"]})
            else:
                out.append(full)
        return out


def main():
    parser = argparse.ArgumentParser(description="Query the Robo-Advisor Machine-Readable Knowledge Base (V2)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("stats", help="Show knowledge base statistics")

    p_search = sub.add_parser("search", help="Full-text BM25 search across all 180 documents & 1,226 PDF pages")
    p_search.add_argument("query", help="Search keywords or FTS5 expression")
    p_search.add_argument("--company", choices=["Wealthfront", "Betterment", "Acorns", "Reference"])
    p_search.add_argument("--limit", type=int, default=8)

    p_rules = sub.add_parser("rules", help="List structured machine-readable product/algorithm rules")
    p_rules.add_argument("--company", choices=["Wealthfront", "Betterment", "Acorns", "Yaojin_Target"])
    p_rules.add_argument("--domain")

    p_arch = sub.add_parser("arch", help="Dump structured architecture graph for a system")
    p_arch.add_argument("system", choices=["wealthfront", "betterment", "acorns", "yaojin_target"])

    p_fsm = sub.add_parser("fsm", help="Dump formal finite state machines (states, guards, actions, invariants)")
    p_fsm.add_argument("--id", dest="fsm_id", help="Specific FSM ID")
    p_fsm.add_argument("--company", choices=["Wealthfront", "Betterment", "Acorns", "Yaojin_Target"])

    p_mat = sub.add_parser("matrix", help="Query the 18-dimension x 4-system subsystem coverage matrix")
    p_mat.add_argument("--system", choices=["wealthfront", "betterment", "acorns", "yaojin_target"])
    p_mat.add_argument("--dim", help="Dimension ID (e.g. DIM_01 .. DIM_18)")
    p_mat.add_argument("--status", choices=["implemented", "partial", "not_implemented", "blindspot_warning", "target_design"])

    p_metrics = sub.add_parser("metrics", help="List verified financial, regulatory AUM, pricing & model metrics")
    p_metrics.add_argument("--company", choices=["Wealthfront", "Betterment", "Acorns"])

    p_tables = sub.add_parser("tables", help="List structured tables extracted from whitepapers & disclosures")
    p_tables.add_argument("--company", choices=["Wealthfront", "Betterment", "Acorns", "Reference"])
    p_tables.add_argument("--limit", type=int, default=10)

    p_op = sub.add_parser("opmodel", help="Inspect V3 4-pillar operating models (runtime arch, runtime logic, audience, product forms)")
    p_op.add_argument("--company", choices=["wealthfront", "betterment", "acorns"])
    p_op.add_argument("--pillar", choices=["runtime_architecture", "runtime_logic", "service_audience", "product_forms"])

    args = parser.parse_args()
    kb = RoboAdvisorKB()
    try:
        if args.cmd == "stats":
            print(json.dumps(kb.stats(), ensure_ascii=False, indent=2))
        elif args.cmd == "search":
            print(json.dumps(kb.search_chunks(args.query, args.company, args.limit), ensure_ascii=False, indent=2))
        elif args.cmd == "rules":
            print(json.dumps(kb.query_rules(args.company, args.domain), ensure_ascii=False, indent=2))
        elif args.cmd == "arch":
            print(json.dumps(kb.query_architecture(args.system), ensure_ascii=False, indent=2))
        elif args.cmd == "fsm":
            print(json.dumps(kb.query_fsm(args.fsm_id, args.company), ensure_ascii=False, indent=2))
        elif args.cmd == "matrix":
            print(json.dumps(kb.query_matrix(args.system, args.dim, args.status), ensure_ascii=False, indent=2))
        elif args.cmd == "metrics":
            print(json.dumps(kb.query_metrics(args.company), ensure_ascii=False, indent=2))
        elif args.cmd == "tables":
            print(json.dumps(kb.query_tables(args.company, args.limit), ensure_ascii=False, indent=2))
        elif args.cmd == "opmodel":
            print(json.dumps(kb.query_operating_model(args.company, args.pillar), ensure_ascii=False, indent=2))
    finally:
        kb.close()


if __name__ == "__main__":
    main()
