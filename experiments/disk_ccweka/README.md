# Claude Code WEKA 分层 KV 缓存实验

目录组织沿用 disk_swe。scripts/ 存放数据转换和校验入口，configs/ 存放实验配置，analysis/ 存放分析结果。

转换脚本位于 scripts/prepare_weka.py，默认读本地 cc-traces-weka-062126/traces.jsonl。生成 requests.jsonl、source_requests.jsonl 和 manifest.json，产物仍在数据目录，按模型标记复用源长度和前缀哈希。

    ~/.venvs/aisim/bin/python experiments/disk_ccweka/scripts/prepare_weka.py
    ~/.venvs/aisim/bin/python experiments/disk_ccweka/scripts/validate_weka_bundle.py \
      ~/project/data/cc-traces-weka-062126/derived/mooncake-v1/cc-traces-weka-062126-lt700000

默认目标模型为 MiniMax-M2.5。按输入与原始输出合计严格小于 700,000 token 筛选，保留源数据的零输出长度。主请求与子 Agent 调用都展开为独立的 Mooncake 请求。直接将根会话相对秒数转成毫秒并排序，各根会话沿用各自零点。侧表保留根会话、子 Agent 和原模型标识。64-token 哈希按根会话重新编号，同一根会话的主 Agent 和子 Agent 共用编号空间。

该数据包用于开放式回放。普通 Mooncake 回放按记录时间发送调用，SHA256 和 64-token 输入块长由通用实验入口读取。使用本包时将引擎的上下文上限设为至少 700,000，这一档用于 AISim 合成压力测试。源文件与许可证信息见生成包的 manifest.json。

## MiniMax 0.05 QPS 基线

使用 cc-traces-weka-062126-lt700000-quarter-sessions-qps0.05-tail6h 数据包。以种子 42 先随机保留 196 个根会话，再从中随机保留 98 个。沿用会话错峰启动，最后一个会话启动后保留 6 小时。每组回放 97 个根会话中的 19,040 条请求，目标 0.05 QPS。speedup=1，保留原始输出长度。

35 组配置放在 configs/quarter-sessions-qps0p05-tail6h/。沿用 SWE MiniMax 场景 1 的 H100 SXM 64 GB、1P1D 和 TP8／EP8。P 侧扫描 64、128、256、384、512、1024、2048 GB DRAM 与 1、2、4、8、16 GB/s／TP 的 SSD 读带宽。双路并行模式按 DRAM、SSD 读带宽从两端向中间取组，每组进程树内存预算为 9 GB。

    ~/project/tmp/aisim-output-limit-validation/venv/bin/python -u \
      experiments/disk_ccweka/scripts/run_baselines.py --outside-in --parallel-memory-gb 9

运行脚本在每次状态变化时同步更新 minimax_experiments.md 和 minimax_experiments.html。重启脚本会跳过同一数据包下已有完成记录的配置。

    tail -F /mnt/d/aisim-results/ccweka-minimax-h100-baseline-quarter-sessions-qps0p05-tail6h/pipeline.log

执行中的每组实验会在其 runs/<运行时间>/run.log 中记录已完成请求数和已用时间。进入回放时写出首行，回放期间每隔约 30 秒更新。积累约两分钟的样本后，按最近五分钟内的请求完成速率估算当前组的剩余回放时间。没有足够样本或请求完成数停滞时显示 unavailable。回放结束时写出最终计数。pipeline.log 显示组间进度。
