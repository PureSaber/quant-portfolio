# Studio 离线组合回放

工作区使用相邻的源码仓库。进入工作区父目录，用 Python 3.12 和 quant-crunchdao 的研究环境
（requirements.lock）运行。下列命令仅在新目录生成合成示例。重复试验时请换用空目录名。

```powershell
$repos = 'quant-portfolio','quant-studio','quant-execution','quant-risk-monitor','quant-paper-sim','quant-data-kit','quant-factors','quant-lab','sklearn-stock-trend'
$env:PYTHONPATH = ($repos | ForEach-Object { (Resolve-Path "$_/src").Path }) -join ';'
python quant-portfolio/scripts/studio_sample.py studio-example
python quant-portfolio/scripts/studio_replay.py . studio-example --data studio-example
Get-Content studio-example/result.json -Encoding utf8
```

检查 result.json 的 book.error 小于 0.01，并核对 path.csv、risk.csv、account/nav.csv。
在 Studio 启动进程设置环境变量 QUANT_STUDIO_PORTFOLIO_DATA 为示例目录的绝对路径，
选择历史段、A 股、CTA、美股配对及动态损失预算即可复核。样例不包括复核段或加密资产。
使用独立研究环境，避免修改其他任务锁定的执行引擎。

## 输入

- 组合默认读取研究地图旁 portfolio-study-1216/inputs.csv。date 为连续周五，
  segment 为 history 或 review，cn、cta、arb、us、carry、benchmark 为单位净值，
  fx 为人民币兑每美元的价格，closed 是休市标记。arb 和 us 在回放时换算为人民币。
  共同区间另需 satellites.csv 的 date 和 crypto 周收益率。合成策略份额共享现金，
  不包含底层合约逐笔撮合。历史回放不会向券商发送订单。
- 指数预测依赖地图旁 regime-timing 下的 hs300-daily.csv、csi500-daily.csv 或
  csi1000-daily.csv，读取 return_date 和 market_return。按时间隔离训练和测试。
- CTA 和加密独立研究分别读取相邻仓的 quant-cta/runs/fourth/nav.csv 和
  quant-crypto-research/runs/third-final/daily.csv。这些研究数据由本机提供。
- 自选组合的后续记录使用每周五同口径人民币净值。第一个观察周重新起算本金，
  后续必须连续，重放会对比之前的账本。保留整个实验目录及对应的源码版本。
