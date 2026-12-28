"""Generate real Excel workbooks with literal text cells for all user-supplied data."""

from datetime import datetime, timedelta, timezone
from io import BytesIO

from xlsxwriter import Workbook


def local_time(timestamp):
    if timestamp:
        return datetime.fromisoformat(timestamp).astimezone(
            timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    return ""


def spreadsheet(students: list[dict], enrolled: dict, catalog: dict) -> bytes:
    buffer = BytesIO()
    with Workbook(buffer, {"in_memory": True, "strings_to_formulas": False,
                           "strings_to_urls": False, "strings_to_numbers": False}) as book:
        book.set_properties({"title": "智能投顾虚拟仿真实验平台 · 实验成绩"})
        label = book.add_format({"bg_color": "#10554B", "font_color": "#FFFFFF", "bold": True,
                                 "valign": "vcenter"})
        text = book.add_format({"valign": "vcenter", "text_wrap": True})
        grades = book.add_format({"bold": True, "font_color": "#0B594C", "num_format": "0.0",
                                  "valign": "vcenter", "bg_color": "#E5F2EF"})
        change = book.add_format({"num_format": "+0.0;[Red]-0.0;0.0", "valign": "vcenter"})
        amount = book.add_format({"num_format": "#,##0.00;[Red]-#,##0.00", "valign": "vcenter"})
        ratio = book.add_format({"num_format": "0.00%", "valign": "vcenter"})
        roles = {r["id"]: r for r in catalog["roles"]}

        def sheet(name, headers, widths):
            page = book.add_worksheet(name)
            page.hide_gridlines(2)
            page.freeze_panes(1, 2)
            page.set_row(0, 29)
            page.write_row(0, 0, headers, label)
            for i, width in enumerate(widths):
                page.set_column(i, i, width)
            page.set_landscape()
            page.fit_to_pages(1, 0)
            page.repeat_rows(0)
            return page

        summary = sheet("实验成绩", ["学生姓名", "学号", "分数", "评语", "班级", "进度", "投资角色",
                       "净收益额（元）", "收益率", "最大回撤", "累计手续费（元）", "成交笔数", "更新于（北京时间）"],
                        [16, 22, 10, 62, 26, 16, 16, 18, 14, 14, 20, 12, 25])
        stages = sheet("阶段报告", ["学生姓名", "学号", "阶段", "市场情景", "分数", "评语", "净收益额（元）",
                       "期末资产（元）", "期末现金占比", "期末风险资产占比", "结算于（北京时间）"],
                       [16, 22, 10, 18, 10, 62, 18, 18, 18, 20, 25])
        trades = sheet("成交记录", ["学生姓名", "学号", "阶段", "资产", "方向", "份数", "成交价", "金额（元）",
                       "手续费（元）", "剩余现金（元）", "成交于（北京时间）", "成交后得分", "分数变化"],
                       [16, 22, 10, 19, 10, 14, 14, 17, 14, 17, 25, 15, 14])
        stage_row = trade_row = 0
        for index, person in enumerate(students, 1):
            name, number = person["name"], person["studentNo"]
            state = person["simulation"]
            summary.set_row(index, 58)
            summary.write_row(index, 0, [name, number], text)
            summary.write(index, 4, "、".join(enrolled.get(person["id"], [])) or "未分班", text)
            if not state:
                summary.write(index, 3, "尚未选择投资角色。", text)
                summary.write(index, 5, "未开始", text)
                continue
            summary.write(index, 2, state["score"], grades)
            summary.write(index, 3, state["comment"], text)
            progress = "已完成" if state["completed"] else f"第 {state['stageIndex'] + 1} 期进行中"
            summary.write_row(index, 5, [progress, roles[state["roleId"]]["name"]], text)
            summary.write(index, 7, state["profit"], amount)
            summary.write_row(index, 8, [state["returnRate"], state["maxDrawdown"]], ratio)
            summary.write(index, 10, state["fees"], amount)
            summary.write_row(index, 11, [len(state["trades"]), local_time(person["updatedAt"])], text)
            for report in state["reports"]:
                stage_row += 1
                stages.set_row(stage_row, 58)
                stages.write_row(stage_row, 0, [name, number, report["stageIndex"]+1, report["title"]], text)
                stages.write(stage_row, 4, report["score"], grades)
                stages.write(stage_row, 5, report["comment"], text)
                closing = report["closing"]
                stages.write_row(stage_row, 6, [report["profit"], closing["totalValue"]], amount)
                stages.write_row(stage_row, 8, [closing["cashWeight"], closing["riskWeight"]], ratio)
                stages.write(stage_row, 10, local_time(report.get("createdAt")), text)
            for order in state["trades"]:
                trade_row += 1
                trades.set_row(trade_row, 22)
                trades.write_row(trade_row, 0, [name, number, order["stageIndex"]+1, order["name"],
                                 "买入" if order["side"] == "buy" else "卖出", order["quantity"]], text)
                trades.write_row(trade_row, 6, [order["price"], order["amount"], order["fee"],
                                 order["cashAfter"]], amount)
                trades.write(trade_row, 10, local_time(order.get("createdAt")), text)
                trades.write(trade_row, 11, order.get("scoreAfter"), grades)
                trades.write(trade_row, 12, order.get("scoreDelta"), change)
        for page, count, last_col in ((summary, len(students), 12), (stages, stage_row, 10),
                                      (trades, trade_row, 12)):
            page.autofilter(0, 0, count, last_col)
    return buffer.getvalue()
