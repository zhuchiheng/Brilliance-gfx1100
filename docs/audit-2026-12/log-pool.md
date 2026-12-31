# 历史日志数字池（2026-12-31 离线扫描，goal 第 0 层复审）

原料：`E:\software\radiance-qwen4\`（含 archive-20261231\）966 个 log/txt，326 个含 MEDIAN 行。
时代分布：clean=157、E2-window=139、seed-collapse=18、fullresid-preGate=1、transition=11。
断层口径：<12-17=STREAM；12-17/18/19=fullresid-preGate；12-22 14:00–12-23 08:34=seed-collapse；12-28 21:46–12-30 18:56=E2-window；其余 clean。

⚠️ 方法论注记：temp=0 确定性协议下**同臂重复 acc 恒等属正常**；no-op 签名必须比对**异臂 per-run 全字段**（tok/step、draft_n/acc_n），本表 acc 恒等标记仅作线索不作判定。

| family | era | arms (median tps / acc) | Δtps vs first arm |
|---|---|---|---|
| exp29-mx1h | clean | off=131/16.2% on=130.7/16.2% | -0.2% |
| exp29-span2 | clean | base=159.7/22% baseram=160.2/22% | 0.3% |
| exp29-v4pf | clean | off=143.1/18.9% on=142.5/18.9% | -0.4% |
| exp59-prodchain7 | E2-window | rep1=197.5/36.4% rep2=195.8/36.4% rep3=197.7/36.4% | -0.9% 0.1% |
| exp89-p3all-400k | E2-window | rep2=146/24.6% single=154.2/24.6% | 5.6% |
| exp89-p3base-400k | E2-window | rep2=156.5/24.6% single=157.1/24.6% | 0.4% |
| lawless-3 | clean | rep1=186.2/44.7% rep2=186.1/44.7% | -0.1% |
| lawless-4 | clean | rep1=204.2/47.1% rep2=207.2/47.1% | 1.5% |
| lawless-5 | clean | rep1=192.8/41.9% rep2=192/41.9% | -0.4% |
| lawless-6 | clean | rep1=143.7/22.7% rep2=143/22.7% | -0.5% |
| lawless-7 | clean | rep1=197.8/36.4% rep2=196.4/36.4% | -0.7% |
| wetapf-w3g | E2-window | rep1=180/24.1% rep2=180.8/24.1% | 0.4% |
| beta | E2-window | beta05=165.7/23% beta10=205.2/31.7% | 23.8% |
| c6rev | clean | c0=230.7/33% c6=206.1/26.9% | -10.7% |
| chain | E2-window | c0=157.5/33.3% c3=155.9/26% c6=186.2/27% | -1.0% 18.2% |
| conf | E2-window | c0=188.1/27.6% c6=196.9/30.4% | 4.7% |
| dbonus | E2-window | B=192/28.1% C=201.1/29.5% | 4.7% |
| exp29 | clean | span2=142.9/23.7% tokspur=178.1/27.3% | 24.6% |
| exp29-8098 | clean | off=188.5/30.7% on=176.7/28.2% | -6.3% |
| exp29-qsa3 | clean | default=220.3/42.3% wire=189.8/38.4% | -13.8% |
| exp52-chain15-400k | E2-window | rep3=136.3/11.7% single=143.6/13.5% | 5.4% |
| exp52-tree400k | E2-window | rep3=215.1/23% single=138.6/15% | -35.6% |
| exp53-tree | E2-window | w10=205.7/28.8% w11=186.5/24.2% w12=155.8/16.9% w13=182.5/22.8% w14=190.4/23.7% w15=215/23% w8=166/24.7% w9=206.4/30.2% | -9.3% -24.3% -11.3% -7.4% 4.5% -19.3% 0.3% |
| exp53b-tree | E2-window | w10=209.9/27.6% w15=198.2/20.8% w9=223/30.7% | -5.6% 6.2% |
| exp59-tree9t125 | E2-window | rep1=220.3/33.3% rep2=210.9/30.5% rep3=212.2/32% | -4.3% -3.7% |
| exp59-tree9t15 | E2-window | rep1=222.3/33% rep2=198.6/30.4% rep3=219.5/31.6% | -10.7% -1.3% |
| exp88-tree9base-400k | E2-window | rep2=230.8/36.2% single=219.2/31.6% | -5.0% |
| exp88-tree9cal-400k | E2-window | rep2=191.6/27% single=198.6/29.2% | 3.7% |
| fine-c5 | E2-window | rep1=165.9/24.4% rep2=181.3/24.2% | 9.3% |
| fine-c7 | E2-window | rep1=185.3/27% rep2=175.8/25.6% | -5.1% |
| h2h | E2-window | c4=183.7/27.9% c6=205.1/28.4% | 11.6% |
| wetap-d0 | E2-window | rep1=197.5/29.5% rep2=205/28.4% | 3.8% |
| wetap-d01 | E2-window | rep1=206.2/29.2% rep2=197.3/27% | -4.3% |
| wetap-d03 | E2-window | rep1=204.2/32% rep2=207.4/30.7% | 1.6% |
| wetap-d06 | E2-window | rep1=176/27% rep2=204.1/30.7% | 16.0% |
| wetap-d10 | E2-window | rep1=134.2/18.5% rep2=141.7/17.3% | 5.6% |
| wetapf | E2-window | w0=205.1/28.4% w3=181.5/24.1% w4=181.3/24.1% | -11.5% -11.6% |
| wh2h-d0 | E2-window | rep1=202.1/28.1% rep2=208.9/29.5% rep3=205.1/28.4% | 3.4% 1.5% |
| wh2h-d01 | E2-window | rep1=204.7/29.5% rep2=211.2/29.2% rep3=225.5/31.6% | 3.2% 10.2% |
| wh2h-d02 | E2-window | rep1=213/30.4% rep2=210.2/29.2% rep3=211.2/29.5% | -1.3% -0.8% |
| wh2h-d03 | E2-window | rep1=195.2/29.5% rep2=218/31.6% rep3=229.1/33.3% | 11.7% 17.4% |
