"""Self-contained Studio NAV comparison and exposure map."""

from html import escape

import pandas as pd
from strategy_account import compare

NAMES = {
    "equal": "资金等权",
    "erc": "风险平价",
    "minvar": "最小方差",
    "inverse": "逆波动",
    "hrp": "分层风险平价",
    "diversify": "最大分散",
    "vol": "目标波动 6%",
    "regime": "市场状态",
    "stacked": "状态叠加波动控制",
    "budget": "动态损失预算",
    "drop_arb": "A 股与 CTA 各半",
    "cash_arb": "统计套利换人民币现金",
    "cash": "全现金",
    "no_metals": "扣掉金银贡献",
    "usd_cash": "统计套利换美元现金",
    "half_fx": "汇率损益减半",
    "budget_constant": "固定仓位对照",
}
SOURCES = {
    "cn": "A 股多因子",
    "gold_silver": "黄金与白银",
    "cta": "其余七种期货",
    "arb": "美股配对本币",
    "fx_translation": "美元折算",
    "fees": "调仓费",
}
FACTORS = {
    ("cn", "cta"): "A 股多因子 × CTA",
    ("active", "cta"): "A 股超额 × CTA",
    ("gold", "vx"): "黄金趋势 × VX 趋势",
    ("carry", "crypto"): "商品期限结构 × 加密资金费",
    ("arb", "us"): "美股配对 × 美股选股",
    ("arb", "active"): "美股配对 × A 股超额",
    ("arb", "base"): "美股配对 × 原两策略",
    ("fx", "base"): "美元汇率 × 原两策略",
}

STYLE = """
*{box-sizing:border-box}body{background:#f2f4f5;color:#162d3b;margin:0;font:15px/1.7 'Segoe UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1130px;padding:30px 28px;margin:auto}header{background:#102d3c;color:white;padding:28px 34px;border-radius:16px}
small,small a{color:#92e3c7;letter-spacing:2px}h1{font-size:clamp(24px,4vw,36px);margin:6px 0}header p{color:#d2e4e9;margin:0}
nav{display:flex;flex-wrap:wrap;gap:8px;margin:20px 0}button{font:inherit;border:1px solid #ccd6dc;background:white;padding:7px 16px;cursor:pointer;border-radius:9px}
button[aria-pressed=true]{background:#087862;color:white;border-color:#087862}
section.box,.chart-card{background:#fff;padding:22px 26px;border:1px solid #dbe3e6;border-radius:15px;margin-bottom:16px}
h2{font-size:20px;margin:0 0 10px}h3{font-size:16px;margin:0 0 6px}p{margin:6px 0 12px}.muted,footer{color:#526776;font-size:14px}
.kpi{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:16px}.kpi div{background:#e0eee9;padding:16px 23px;border-radius:12px}.kpi b{display:block;font-size:30px;line-height:1.35}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.grid>*{min-width:0}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}td,th{text-align:right;border-bottom:1px solid #e9edf0;padding:6px 8px}th{color:#536673;font-weight:500}
td:first-child,th:first-child{text-align:left}tr:hover{background:#f5f8fc}tr.major{background:#ecf7f2;font-weight:600}
.bar{width:140px;background:linear-gradient(90deg,transparent 49.5%,#b1bdc4 49.5%,#b1bdc4 50.5%,transparent 50.5%);height:12px;position:relative}.bar i{position:absolute;height:100%;border-radius:2px}
.scroll{overflow:auto}a{color:#126357;text-decoration:underline;text-underline-offset:3px}details{margin-top:12px}summary{cursor:pointer;color:#126357}footer{padding:12px}
@media(max-width:850px){main{padding:14px}.grid,.kpi{grid-template-columns:1fr}.kpi{gap:6px}.kpi div{display:flex;align-items:center;justify-content:space-between}.kpi b{font-size:22px}section.box,header{padding:16px}.chart-card{padding:6px}}
"""


def pct(x):
    return f"{x:.2%}"


def table(headers, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{s}</th>" for s in headers)
        + "</tr></thead><tbody>"
        + "".join(
            ('<tr class="major">' if row[0] in ["资金等权", "目标波动 6%"] else "<tr>")
            + "".join(f"<td>{s}</td>" for s in row)
            + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def bars(values):
    high = max(abs(values).max(), 1e-8)
    rows = []
    for name, value in values.items():
        width = abs(value) / high * 50
        start = 50 if value >= 0 else 50 - width
        color = "#087862" if value >= 0 else "#c5733b"
        bar = f'<div class="bar"><i style="left:{start}%;width:{width}%;background:{color}"></i></div>'
        rows.append([SOURCES[name], bar, pct(value)])
    return table(["来源", "负 ← 0 → 正", "贡献"], rows)


def report(out):
    def load(name):
        return pd.read_csv(out / (name + ".csv"))

    c = load("comparison")
    checks = load("accounts")
    lot = load("lot_stress")
    attr = load("attribution")
    links = {
        "comparison": "配置与成本",
        "paths": "逐周持仓",
        "overlap": "重叠检验",
        "rolling_risk": "滚动风险",
        "attribution": "收益归因",
        "accounts": "对账",
        "lot_stress": "整手压力",
        "timing_ablation": "择时对照",
    }
    body = []
    for seg, title in [("review", "2026 复核"), ("history", "前段回放")]:
        u = c.query("segment==@seg and mode=='cny' and bp==5").set_index("policy")
        eq = u.loc["equal"]
        data = (
            attr.query("segment==@seg and mode=='cny' and policy=='equal'")
            .set_index("component")
            .loc[list(SOURCES)]
        )
        diff = eq.total - u.loc["cash_arb", "total"]
        body.append(f"""<article id="{seg}" {"" if seg == "review" else "hidden"}>
        <p class="muted">{title}　{eq["first"]} 至 {eq["last"]} · {eq.weeks} 周 · 初始 1,000 万元 · 人民币计价</p>
        <div class="kpi"><div>等权组合累计净收益<b>{pct(eq.total)}</b></div><div>相对留人民币现金<b>{diff * 100:+.2f} 个百分点</b></div><div>扣掉金银后的组合收益<b>{pct(u.loc["no_metals", "total"])}</b></div></div>
        <section class="box"><h2>01　等权组合的收益与风险来自哪里</h2>
        <div class="grid"><div><h3>累计收益贡献 · 占初始资金</h3>{bars(data.return_points)}</div>
        <div><h3>组合方差贡献 · 按周度损益计算</h3>{bars(data.variance_share)}</div></div>
        <p class="muted">CTA 拆为金银和其余七个品种。美股配对拆为策略本币损益与美元折算，交叉项归折算。负方差贡献意味着该项在这段时间抵消了部分组合波动。</p></section>""")

        def comparison(methods, frame=u):
            rows = []
            for key in methods:
                row = frame.loc[key]
                rows.append(
                    [
                        NAMES[key],
                        pct(row.total),
                        pct(row.vol),
                        pct(row.drawdown),
                        pct(row.exposure),
                        f"{row.turnover:.2f}×",
                        f"{row.fees * 10000:.1f}",
                    ]
                )
            return table(
                ["配置", "累计净收益", "年化波动", "最大回撤", "平均仓位", "双边换手", "费用 bp"],
                rows,
            )

        local = c.query("segment==@seg and mode=='local' and policy=='equal'").iloc[0]
        four = c.query("segment==@seg and mode=='four'").set_index("policy")
        body.append(f"""<section class="box"><h2>02　同样一笔钱，怎样分配</h2>
        {comparison(["equal", "inverse", "erc", "minvar", "hrp", "diversify", "vol", "regime", "stacked", "budget", "budget_constant"])}
        <p class="muted">使用调仓前已结束的 26 周估计风险。每四周调仓，整周休市顺延，仓位随市值漂移。保留 1% 现金，对每笔买卖各收 5 bp。固定仓位对照事后匹配动态预算的平均目标仓位。</p>
        <details open><summary>拆开美元、策略和金银的影响</summary>
        {comparison(["drop_arb", "cash_arb", "usd_cash", "equal", "half_fx", "no_metals", "cash"])}
        <p>仅合成本币收益为 {pct(local.total)}。美元现金和人民币现金均不计息。汇率减半按折算损益的一半计算，未扣对冲成本。扣掉金银沿用原 CTA 资金分母和其余持仓。</p>
        <p>等权相对人民币现金替代组的收益差，四周成组重采样 95% 区间为 {eq.low * 100:+.2f} 至 {eq.high * 100:+.2f} 个百分点。仅衡量这段收益路径的不确定性。</p></details>
        <details><summary>增加第四个策略 · 美股选股</summary><p>共同截止 {four.loc["equal", "last"]}。四策略等权 {pct(four.loc["equal", "total"])}，同日期三策略等权 {pct(four.loc["drop_us", "total"])}，第四份留现金 {pct(four.loc["cash_us", "total"])}。</p></details></section>""")
        pairs = load("overlap").query("segment==@seg")
        lines = [
            [FACTORS[r.a, r.b], r.n, f"{r.corr:+.2f}", r.down_n, f"{r.down_corr:+.2f}"]
            for r in pairs.itertuples()
            if (r.a, r.b) in FACTORS
        ]
        ind = load(seg + "_industry").set_index("date")
        sectors = ind.T.groupby(ind.columns.str[0]).sum().T.mean()
        style = (
            load("arb_style")
            .set_index("signal")
            .loc[ind.index.min() : ind.index.max()]
            .abs()
            .mean()
        )
        timing = load("timing_ablation").query("segment==@seg").set_index("name")
        body.append(f"""<section class="box"><h2>03　跨策略风险重叠</h2>
        {table(["本币收益或贡献", "共同周", "相关", "A 股下跌周", "下跌期相关"], lines)}
        <p class="muted">包含配置预热期。A 股超额扣除原基准。原两策略为 A 股与 CTA 各半。VX 和加密仅比较有共同数据的周，加密损益按初始现货资金计。相关性不能确认两个策略由同一种因素驱动。</p>
        <p>A 股制造业平均占净值 {pct(sectors.get("C", 0))}，金融业 {pct(sectors.get("J", 0))}。美股配对在对冲前的股票行业净权重绝对值，每日最大值平均 {pct(style.max_sector_net)}，60 日动量排名净暴露绝对值平均 {style.momentum_rank:.3f}。两地行业分类不同。</p>
        <p>把 A 股替换为沪深 300 做择时对照，在 {int(timing.loc["both", "n"])} 个可比较周内，两套规则同时减仓 {int(timing.loc["both", "overlap"])} 周。无控制收益 {pct(timing.loc["none", "total"])}，单独择时 {pct(timing.loc["timing", "total"])}，单独全局控波 {pct(timing.loc["global", "total"])}，叠加后 {pct(timing.loc["both", "total"])}。</p></section>""")
        s = checks.query("segment==@seg")
        l = lot.query("segment==@seg")
        body.append(f"""<section class="box"><h2>04　共享资金账户核对</h2><p>四条独立对照路径，合计 {s.orders.sum()} 笔模拟成交。逐周核对现金和净值，最大误差 {s.error.max():.6f} 元。另按模拟盘每手 100 份复算等权与动态预算，期末差额分别为 {l.iloc[1].delta:+,.2f} 元、{l.iloc[0].delta:+,.2f} 元。</p>
        <p class="muted">买卖的是合成策略份额，按周末净值估值，即时结算。底层持仓的交易成本已计入原净值，未模拟实际跨境调拨、融资及跨市场保证金互抵。</p></section>{compare(out / seg)}</article>""")
    html = (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>多策略组合研究</title><style>"""
        + STYLE
        + """</style><main>
    <header><small>QUANT PORTFOLIO　 /　 研究回放</small><h1>一个账户，三种收益来源</h1><p>A 股多因子　·　上期所九品种趋势　·　美股统计套利</p></header>
    <nav><button aria-pressed="true" data-id="review">2026 复核</button><button aria-pressed="false" data-id="history">2023 – 2025 回放</button></nav>"""
        + "".join(body)
        + """
    <footer>两期独立起账。2026 年沿用前段末尾的风险估计，未跨空档计收益。底层历史已看过，复核不能替代未来样本。<br>"""
        + "　".join(f'<a href="{escape(k)}.csv">{v}</a>' for k, v in links.items())
        + """</footer></main>
    <script>document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{
    document.querySelectorAll('article').forEach(a=>a.hidden=a.id!==b.dataset.id);
    document.querySelectorAll('nav button').forEach(c=>c.setAttribute('aria-pressed',String(c===b)))})</script></html>"""
    )
    (out / "index.html").write_text(html, encoding="utf8")
