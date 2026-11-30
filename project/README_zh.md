# Nebula 复现：数据集与预处理说明

本文说明我们对 Quo Vadis Speakeasy 数据集做了哪些预处理、得到了什么数据，以及检查中发现的数据集本身的问题。
复现的论文是 Trizna et al., *Nebula: Self-Attention for Dynamic Malware Analysis*, IEEE TIFS 2024（[代码](https://github.com/dtrizna/nebula)）。

## 1. 原始数据集

- 来源：Hugging Face [`dtrizna/quovadis-speakeasy`](https://huggingface.co/datasets/dtrizna/quovadis-speakeasy)（Apache-2.0，无需申请），约 5.5 GB。
- 内容：作者用 Speakeasy 模拟器运行 32 位 Windows PE 文件后得到的**行为报告（JSON）**。数据集中只有报告，没有恶意程序本身。
- 划分：按时间划分。训练集在 2022 年 1 月收集，测试集在 2022 年 4 月收集。
- 标签：由所在文件夹决定。`report_clean` 和 `report_windows_syswow64` 为良性（0），其余 7 个家族为恶意（1）。

下载命令：

```powershell
hf download dtrizna/quovadis-speakeasy --repo-type dataset --local-dir D:\data\quovadis-speakeasy
```

目录结构：

```
quovadis-speakeasy/
  windows_emulation_trainset/
    report_backdoor/0..16/*.json     # 注意：这两个文件夹被拆分成了子文件夹
    report_clean/0..16/*.json
    report_coinminer/*.json  ...  report_windows_syswow64/*.json
  windows_emulation_testset/
    report_*/*.json
```

每个 JSON 是一个**入口点（entry point）列表**，列表中有程序主入口 `module_entry` 和它创建的线程 `thread`。约 93% 的报告只有 1 个入口点。每个入口点的主要字段如下：

| 字段 | 内容 | 出现频率（抽样 291 份测试报告） |
|---|---|---|
| `apis` | API 调用序列，每条包含 `pc`、`api_name`、`args`、`ret_val` | 全部 |
| `ep_type`, `start_addr`, `ep_args`, `apihash`, `ret_val`, `error`, `dynamic_code_segments` | 入口类型、地址、模拟错误等 | 全部 |
| `registry_access` | 注册表操作 | 约 12% |
| `file_access` | 文件操作 | 约 12% |
| `network_events` | 网络连接、DNS | 约 3% |
| `dropped_files`, `process_events`, `handled_exceptions` | 释放的文件、进程事件、异常 | 很少 |

## 2. 预处理流程

脚本是 [`preprocess.py`](preprocess.py)。核心步骤直接调用 Nebula 的函数（代码固定在 commit `1343ae1`），与论文保持一致。

1. **递归读取全部报告。** 训练集的 `report_backdoor`、`report_clean` 被拆成了 `0..16` 子文件夹。原仓库的 `read_and_filter_json_folders` 使用 `os.listdir`，会漏读这些文件，所以我们改为递归读取。
2. **打标签。** 按顶层文件夹名标注 0（良性）或 1（恶意），同时记录家族名和文件名中的 sha256。
3. **筛选与规范化**，调用 `PEDynamicFeatureExtractor.filter_and_normalize_report`：
   - **只保留 9 个字段**：`apis.api_name / args / ret_val`、`file_access.event / path`、`registry_access.event / path`、`network_events.traffic.server / port`。`pc` 地址、`error`、访问标志、协议等字段都会被丢弃。
   - **合并入口点**：主入口和所有线程的记录拼接成一份报告。
   - **规范化**：
     - 路径转为小写，盘符替换为 `<drive>`，非默认用户名替换为 `<user>`，环境变量展开，路径中的哈希替换为 `<sha256>`、`<sha1>`、`<md5>`；
     - IP 按类别替换为 `<lopIP>`、`<prvIP>`、`<pubIP>`；
     - DNS 查询按 `.` 拆开；
     - API 参数只保留可打印 ASCII 字符；
     - 网络流量最多保留 256 条。
   - **剔除无信息样本**：只有一条 `MSVBVM60.ordinal_100` 调用的报告会被丢弃。本数据集中实际剔除 0 个。
4. **清理成纯文本。** 统一转小写，`" ' : , [ ] { } \ /` 及其他标点替换为空格，删除字段名（`api_name`、`args`、`path` 等）。
5. **BPE 分词。** 使用作者预训练的 SentencePiece BPE 词表（50,000 个词，`nebula/objects`），得到 token 编号。
6. **截断与保存。** 每个样本最多保存 4,096 个 token（`uint16`，不足的部分补 0），并记录完整长度。基线模型只使用前 512 个 token（与论文一致）；多保存的部分留给长序列实验，这样不用重新预处理。

与原仓库有意保持不同的地方只有两处：递归读取（第 1 步）和保存到 4,096 个 token（第 6 步）。

**示例**：测试集中的一个 ransomware 样本。

```
原始文件 4,001 字节（1 个入口点，8 次 API 调用，之后模拟出错）
→ 筛选后：{"apis":[{"api_name":"msvcrt.__set_app_type","args":["0x1"],"ret_val":null}, ...]}
→ 清理后：apis msvcrt set app type 0x1 none msvcrt p fmode 0x45f0 ...
→ 共 42 个 token：▁apis ▁msvcrt ▁set ▁app ▁type ▁0x1 ▁none ▁msvcrt ▁p ▁fmode ▁0x45f0 ...
```

文件访问记录的规范化示例：

```
原始：{"event":"create","path":"C:\\Windows\\temp\\golfinfo.ini","open_flags":["OPEN_EXISTING"],"access_flags":["GENERIC_READ"]}
处理后：{"event":"create","path":"<drive>\\windows\\temp\\golfinfo.ini"}
```

### 运行方法

```powershell
python preprocess.py --data D:/data/quovadis-speakeasy --out data/processed --max-len 4096
```

使用 15 个进程时约 3.5 分钟完成（测试集 55 秒，训练集 157 秒）。本仓库的根目录就是 Nebula 代码（commit `1343ae1`），在 `project/` 目录下运行即可；需要 `pip install -e ..` 或安装 `numpy pandas sentencepiece orjson nltk scikit-learn lief speakeasy-emulator`。

> **数据位置**：按照 `.gitignore`，npz 文件（约 54 MB）不放进仓库。请从共享 Drive 下载到 `project/data/processed/`，或者用上面的命令自己生成。

## 3. 输出

输出位于 `data/processed/`：

| 文件 | 内容 |
|---|---|
| `trainset_bpe50k_len4096.npz`（44 MB） | 训练集 |
| `testset_bpe50k_len4096.npz`（10 MB） | 测试集 |
| `preprocess_stats.json` | 各划分的统计信息 |

每个 npz 文件包含以下数组：

| 键 | 形状 / 类型 | 含义 |
|---|---|---|
| `X` | (N, 4096) `uint16` | token 编号，0 为补齐 |
| `y` | (N,) `int8` | 标签，0 = 良性，1 = 恶意 |
| `family` | (N,) str | 文件夹名，如 `report_ransomware` |
| `sha256` | (N,) str | 文件名中第一个 `.` 之前的部分 |
| `lens` | (N,) `int32` | 截断前的完整 token 数 |

读取方式：

```python
import numpy as np
d = np.load("data/processed/trainset_bpe50k_len4096.npz")
X = d["X"][:, :512].astype(np.int64)   # 基线使用前 512 个 token
y = d["y"].astype(np.float32)
```

### 统计

| | 训练集 | 测试集 |
|---|---|---|
| 样本数（保留 / 剔除 / 出错） | 75,298 / 0 / 0 | 17,402 / 0 / 0 |
| 恶意 / 良性 | 50,630 / 24,668 | 9,399 / 8,003 |
| token 长度中位数 / 90 分位 | 1,069 / 2,386 | 1,026 / 2,277 |
| **超过 512 token 的比例** | **66.6%** | **63.5%** |
| 超过 4,096 token 的比例 | 0.24% | 0.07% |

| 家族 | 标签 | 训练集 | 测试集 | 训练集长度中位数 | 训练集 >512 比例 |
|---|---|---|---|---|---|
| report_clean | 良性 | 24,433 | 7,944 | 1,124 | 60.0% |
| report_windows_syswow64 | 良性 | 235 | 59 | 57 | 1.7% |
| report_backdoor | 恶意 | 11,061 | 1,940 | 2,310 | 95.3% |
| report_coinminer | 恶意 | 6,891 | 1,684 | 1,216 | 93.8% |
| report_dropper | 恶意 | 8,243 | 252 | 123 | 38.5% |
| report_keylogger | 恶意 | 4,378 | 1,041 | 1,676 | 83.9% |
| report_ransomware | 恶意 | 9,627 | 2,139 | 949 | 56.5% |
| report_rat | 恶意 | 1,697 | 1,258 | 1,132 | 85.5% |
| report_trojan | 恶意 | 8,733 | 1,085 | 562 | 54.5% |

数据集说明页写的训练集总数是 75,301，比我们多 3 个（backdoor、clean、syswow64 各 1 个）。差别来自 3 个 0 字节的 `.err` 文件（模拟失败的记录），它们不是 JSON 报告。

## 4. 检查结果与已知问题

预处理本身的检查全部通过：
- 标签与文件夹完全一致；
- token 编号都在 0–49,999 之内；
- 没有出错或被剔除的样本。

下面这些问题**来自原始数据集或 Nebula 的原始设计**，不是预处理引入的。为了和论文保持可比，我们**没有修改数据**，只在实验和分析中加以考虑。

### 4.1 大量重复报告（原始数据集）

在训练集上逐层核对的结果：

| 比较层级 | 不同序列数 | 处在重复组中的样本 |
|---|---|---|
| 原始文件逐字节 | 65,498 | 14.8% |
| 原始行为记录（API + 文件 + 注册表 + 网络） | 60,872 | 21.4% |
| 筛选与规范化之后 | 60,872 | 21.4% |
| 完整 token 序列 | 60,864 | 21.4% |
| 前 512 个 token | 55,358 | 27.8% |

- 有 21.4% 的样本 sha256 不同（即程序不同），但模拟出的行为完全相同。最大的一组是 1,286 个 dropper，每个都是同样的 210 次 API 调用。
- 预处理几乎不增加重复。截断到 512 个 token 后，重复率再增加约 6 个百分点，例如有一组 4,318 个 ransomware 报告的前 512 个 token 完全相同。
- **影响**：按论文的方式随机做 3 折划分时，每折约 27% 的验证样本（恶意样本中约 35%）在训练折里有完全相同的副本，因此**验证集结果偏乐观**。基线的 val TPR@1e-3 为 0.744、test 为 0.494，这个差距中有一部分来自这里，而不全是概念漂移。
- **对策**：复现论文时保持原来的划分。选择超参数时，按 token 序列的哈希分组划分验证集（GroupKFold），让相同的报告落在同一折。

### 4.2 训练集与测试集重叠（原始数据集）

- 有 446 个 sha256 同时出现在训练集和测试集中，全部属于 keylogger，占测试集 keylogger 的 43%。这些是同一个文件被模拟了两次，只有 5 对 token 完全相同。
- 测试集中约 9.6% 的样本（良性 7.2%，恶意 11.7%）前 512 个 token 与某个训练样本完全相同。
- **影响**：测试集并非完全是"未来的新样本"，keylogger 的检测率可能偏高。补充分析时可以报告去掉重叠样本后的测试结果。

### 4.3 几乎为空的报告（原始数据集，模拟失败）

- 训练集中原始 API 调用不超过 2 次的报告有 5,584 个，其中 ransomware 4,021 个；不少带有 `invalid_fetch`、`invalid_read` 等模拟错误。
- 不超过 10 个 token 的样本：训练集 3,192 个（其中 ransomware 2,846 个，约占训练集 ransomware 的 30%），测试集 178 个（其中 ransomware 只有 22 个）。
- **影响**：模型可能学到"报告短就是 ransomware"这条捷径，而这条捷径在测试集上不成立。这可能是 ransomware 检测率最低（约 0.80）的原因之一。

### 4.4 输入相同但标签不同（原始数据集）

- 按完整 token 序列比较，训练集有 1,118 个这样的样本；只看前 512 个 token 时为 1,177 个。例如有 187 个完全相同的 42-token 报告，其中 162 个是良性、25 个是恶意。
- 这部分错误是任何模型都无法消除的。

### 4.5 `<unk>` 与补齐共用编号 0（Nebula 原始设计）

- 作者 SentencePiece 模型中 `<unk>` 的编号是 0，而 Nebula 补齐也使用 0。
- 约 66% 的训练样本在有效序列中含有 0，主要来自单独出现、不在词表里的字母 `j`。
- 作者的 checkpoint 也是这样训练的，为保持可比没有修改。

### 4.6 预处理规则本身的局限（Nebula 原始设计，可作为改进方向）

- **删除字段名用的是子串替换**，会误伤 API 名。例如删除 `args` 时，`msvcrt.__getmainargs` 变成了 `getmain`。
- **只规范化 IP，不规范化域名。** 例如 WannaCry 的 kill switch 域名 `www.iuqerfsodp9ifjaposdfjhgosurijfaewrwergwea.com` 被原样保留。
- **API 参数中有大量每次运行都会变化的内存地址**（如 `0x1211fc8`），占用了很多 token。
- **丢弃的字段中有安全上有意义的信息**，例如文件访问标志、`dropped_files`、`process_events`。

### 4.7 元数据小问题（本脚本）

`report_windows_syswow64` 的文件名是程序名而不是哈希（如 `Windows.xxx.json`），所以这些样本的 `sha256` 字段实际是程序名，并有 1 个重复（`Windows`）。这只影响元数据，不影响训练和评估。

## 5. 分布差异

- **不同家族的长度差别很大**：dropper 的中位数是 123 个 token，backdoor 是 2,310 个。模型可能把长度当作信号。
- **部分家族在 1 月到 4 月之间变化很大**：keylogger 超过 512 token 的比例从 83.9% 降到 17.1%；dropper 的样本数从 8,243 降到 252。

## 6. 评估代码

所有实验都用 [`eval.py`](eval.py) 打分，这样结果可以直接比较。

- 用**原始 logit** 打分，不用 sigmoid 概率。如果传入的分数都在 [0, 1] 之间，代码会给出警告。
- TPR@FPR 的算法和 Nebula 仓库的 `get_tpr_at_fpr` 相同：在 ROC 曲线上，取 FPR 不超过目标值的点中 TPR 最高的那个。
- F1、Acc 和各家族的检出率用 logit > 0 作阈值。
- **每训练完一个模型，保存一份测试集 logits**：`results/logits/<设置名>_seed<S>_fold<K>.npy`（float32，长度 17,402，顺序与测试集 npz 一致）。
- **改进的判定**：对两个设置共有的 (seed, fold) 逐对求差值。差值的 95% 置信区间全部大于 0，才算改进。

```powershell
python eval.py --base baseline                 # 汇总一个设置
python eval.py --base baseline --new rankloss  # 配对比较
python test_eval.py                            # 自检，约几秒
```

在 Python 中调用：

```python
import eval as ev
y, fam = ev.load_test()
ev.evaluate(y, logits, fam)        # 一个模型的各项指标
ev.compare(y, ev.load_runs("baseline"), ev.load_runs("rankloss"))
```

验证：用作者的 checkpoint 在测试集上算出 TPR@1e-3 = 0.5185、AUC = 0.9586、F1 = 0.8854，与基线 notebook 的结果一致。
