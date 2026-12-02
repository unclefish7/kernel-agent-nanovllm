# Qwen4Exp tiny 纯文本 checkpoint 与 HF 参照

原始模型来自 [malaiwah/qwen4-exp-tiny-random-bf16 的固定版本](https://huggingface.co/malaiwah/qwen4-exp-tiny-random-bf16/tree/90fcdd52d45a200a1b6d446886638af14957117c)。发布者使用 Transformers 5.16.1 的原生多模态类初始化随机 BF16 权重。抽取沿用其文本主干和独立 lm_head，验证范围是纯文本推理。模型启用三层线性注意力、一层 Qwen 稀疏注意力，以及 PLE、MoE 和多残差流。[Transformers 原生模型文档](https://huggingface.co/docs/transformers/model_doc/qwen4_exp)

在仓库根目录执行以下命令。原件在 `tmp/qwen4exp-tiny/source/`，交给 DockerRuntime 或 iterate 的模型在 `tmp/qwen4exp-tiny/text/`。绝对路径、revision、镜像 ID、逐文件字节数和 SHA256 见 `manifest.json`。judge 口径的文本 checkpoint SHA256 是 `e1f48df45bce9b545fec3362af548404b5af039f97cd6637832c6050d32219a2`。

## 复现抽取

```sh
cd /home/jerryjwc/_reps/kernel-agent-nanovllm
q4=tmp/qwen4exp-tiny
receipt=nanovllm_selector/outputs/qwen4_exp_tiny/checkpoint
rev=90fcdd52d45a200a1b6d446886638af14957117c
mkdir -p "$q4/source"
for f in build-manifest.json config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors LICENSE; do
    curl -fL --retry 3 "https://huggingface.co/malaiwah/qwen4-exp-tiny-random-bf16/resolve/$rev/$f" -o "$q4/source/$f" || exit 1
done
/usr/bin/python3 -B "$receipt/extract_text.py" "$q4/source" "$q4/text"
```

原始权重共有 173 个存储张量。脚本逐字节复制 152 个文本和输出头张量，将 `model.language_model.` 前缀换为 `model.`，保留原始专家和 n-gram 分片布局。剥离的 21 个张量属于 `model.visual.`。原始 `text_config` 成为顶层配置，模型和分词器均保留 256 的上限。HF 加载后两个文本主干及 lm_head 的 state_dict 键、dtype、逐项值全部一致，共 111 个张量、307535 个元素。

## 复现 worker 与参照

GPU1 是这组证据使用的物理卡，在隔离容器里显示为 `cuda:0`。实测镜像为 `nanovllm-explore-worker:hf5.16.1`，使用仓库的 ROCm Dockerfile 和 `nanovllm_selector/port/explore/requirements-hf5.16.1.lock`。构建上下文含 wheel 和对应的 `requirements.lock`。已有镜像可直接复现；如需用保留的 wheel 重建，可执行以下命令。

```sh
q4="$PWD/tmp/qwen4exp-tiny"
DOCKER_CONFIG="$q4/client" BUILDX_CONFIG="$q4/client/buildx" TMPDIR="$q4/client/tmp" \
docker build --pull=false --network=none --provenance=false \
    -f nanovllm_selector/port/explore/Dockerfile -t nanovllm-explore-worker:hf5.16.1 "$q4/wheels"
```

以下检查会在 `tmp/qwen4exp-tiny/checks/` 写入新结果。每次 worker 采集有独立 run_id。复跑 chunks 后运行 chunk_replay，它读取刚采集的张量。

```sh
receipt=nanovllm_selector/outputs/qwen4_exp_tiny/checkpoint
for phase in native state worker reference chunks chunk_replay; do
    PYTHONPATH="$PWD" /usr/bin/python3 -B "$receipt/checks/run.py" "$phase" --device 1 || exit 1
done
```

| 证据 | 实际检查 |
|---|---|
| native.json | 两种 wrapper 原生加载、文本 state_dict 比较、公开所有长度和独立输入的全位置全词表 logits；两组最长输入各自贪心生成 8 个词元 |
| state.json | 原生 generate 处理 prefill 和前七次单词元 decode；用 HF 的 kwargs 更新与 prepare 方法消费第八个词元。两个 248-token 请求各有 9 次真实前向 |
| worker-before.json、worker.json | 修补前旧方法缺失的错误，及修补后同镜像、同 248-token 公开请求、同 8 个指定续写 ID 的 worker 结果 |
| reference.json | 仓库 `reference_steps` 接受本地原生 HF 贪心生成的 8 个续写 ID，前缀命中记录均为零。公开与独立请求分别调用 judge 的内置分词及长度逻辑 |
| reference-public.safetensors、reference-holdout.safetensors | 上述 HF 参照的 BF16 全词表 logits，各有 12 和 10 行，每行 264 项。键为 prefill_i、generation_prefill、decode_1 至 decode_8 |
| chunks.json、chunk_replay.json | 真实 worker 运行 11+9+3 再接两步单词元 decode，另开 HF 进程显式构造各段位置、完整掩码，传回同一 DynamicCache；逐个位置比较 lm_head 全输出 |

多模态 wrapper 在 prefill 调用语言主干时传 `inputs_embeds[1,248,64]`、`ple_input_ids[1,248]` 和 `position_ids[4,1,248]`，文本 wrapper 传 `input_ids[1,248]` 和 `position_ids[1,248]`。两个 248-token 请求的 9 次前向均实测四个 decoder 层的 hidden_states、位置嵌入、掩码和 PLE 输入相同。每个 wrapper 在步骤间传回同一缓存对象。两侧每步 cache 字段和张量字节均一致，含三个 LinearAttentionLayer 和一个 DynamicIndexedLayer。最终位置历史为 [3,1,256]。

## 交给内部 agent 的参数

以下是新会话的启动命令。正在使用的输出目录由原会话管理。宿主机使用自带 PyYAML 的 `/usr/bin/python3`，DeepSeek 凭证沿用已有环境。公开验收成功后会话自动调用独立验收。

```sh
cd /home/jerryjwc/_reps/kernel-agent-nanovllm
/usr/bin/python3 -B -m nanovllm_selector.port.iterate --explore \
    --model "$PWD/tmp/qwen4exp-tiny/text" \
    --worker-image nanovllm-explore-worker:hf5.16.1 --hf-attention eager --device 0 \
    --out-dir "$PWD/nanovllm_selector/outputs/qwen4_exp_tiny/reproduction"
```

内置公开使用 [41,82,248]，内置 holdout 使用独立文本的 [248]；两者都保留 8 步 decode。直接调用 DockerRuntime 时设置 `public_case=None`、`hf_attention="eager"` 和物理卡号字符串，评测已有候选时分别用 `evaluate(path, holdout=False)`、`evaluate(path, holdout=True)`。本目录记录的是 HF 参照验证。

## 本次文件和清理

原件、转换后的权重、wheel、Docker 客户端状态、检查脚本及原始运行记录位于 `tmp/qwen4exp-tiny/{source,text,wheels,client,checks}/`。模型使用结束后可在仓库根目录执行 `rm -r -- tmp/qwen4exp-tiny`。归档证据单独在 `nanovllm_selector/outputs/qwen4_exp_tiny/checkpoint/`，只需清理归档时可删除此子目录。镜像不用后可执行 `docker image rm nanovllm-explore-worker:hf5.16.1`。共享基础层和构建缓存由 Docker 管理。
