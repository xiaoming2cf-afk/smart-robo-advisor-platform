"""Execute allowlisted local registry tools in the project Python environment."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.tools.registry import calculate_cash_gap, estimate_redemption, preview_trade_cost

TOOLS = {f.__name__: f for f in (calculate_cash_gap, estimate_redemption, preview_trade_cost)}
try:
    request = json.load(sys.stdin)
    receipt = TOOLS[request['name']](**request['arguments'], request_id='terra-tool-compare')
    print(json.dumps(receipt.to_dict(), ensure_ascii=False))
except Exception as exc:
    print(json.dumps({'status': 'error', 'error': repr(exc)}, ensure_ascii=False))
