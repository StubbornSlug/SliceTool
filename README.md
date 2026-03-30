# SliceTool — SAM 智能抠图桌面工具

根据一张效果图，用 **SAM（Segment Anything）** 点选或自动分割前景元素，导出 **图集（atlas）**、**坐标 JSON**、**单元素 PNG**，以及 **背景修复图**。

## 环境

- Python 3.10+（建议）

## 安装

```bash
cd SliceTool
pip install -r requirements.txt
pip install -r requirements-sam.txt
```

第二行含 PyTorch / transformers，体积较大；首次会从 Hugging Face 下载 `facebook/sam-vit-large`（默认）等模型。显存紧可设环境变量 `SLICETOOL_SAM_MODEL=facebook/sam-vit-base`。

## 运行

```bash
python main.py
```

或：

```bash
python -m slicetool
```

## 使用步骤

1. **国内网络**：程序启动时会默认使用 **hf-mirror.com**（除非你已设置环境变量 `HF_ENDPOINT`），并把 Hub 的 **元数据 / 下载超时** 提高到约 **120s / 300s**（`HF_HUB_ETAG_TIMEOUT` / `HF_HUB_DOWNLOAD_TIMEOUT`，可被环境变量覆盖）。若曾指向官方 Hub 且超时，请去掉该环境变量后**重启程序**，或使用侧栏「使用 hf-mirror 下载模型」并重启。
2. 可选 **预加载 SAM 模型**，避免第一次点击时久等。
3. **打开图片**。勾选 **单点立即抠图**：在目标物体上 **左键** 抠图。新结果与已有图元 **明显重叠** 时会 **删掉被盖住的旧图元**；若点在 **已有图元内部** 再点，会用 **质心 + 当前点** 双前景点 **替换** 该图元以精修。在同一 **72×72 像素网格** 内多次点击时，会自动 **加辅助前景点** 并逐步提高 **形态学闭运算** 强度。**Ctrl+左键** 删除图元，**Shift+左键** 合并两个图元。
4. 复杂边界可关掉「单点立即抠图」：**左键正样本、右键负样本**，再点 **执行多点抠图**。
5. **自动分割全图** 会替换当前图元列表；可调「最小区域面积」等参数。
6. **清空元素列表** 可重来；**导出图集与背景** 生成 `atlas.png`、`atlas.json`、`elements/`、`background.png`。

环境变量 `SLICETOOL_SAM_MODEL` 可改为其它 Hugging Face 上与 Transformers 兼容的 SAM 模型 ID。

### SAM 预加载失败排查

1. 升级依赖（尤其 PyTorch 2.6+ 需较新的 `transformers` / `huggingface_hub`）：  
   `pip install -U -r requirements-sam.txt`
2. 默认已走 hf-mirror；若仍失败可手动指定（PowerShell）：  
   `$env:HF_ENDPOINT="https://hf-mirror.com"`
3. 仍失败时点击弹窗里的 **「显示详细信息」**，把完整报错复制下来便于对照（常见为网络超时、SSL 握手超时、`weights_only` 加载限制等）。极慢网络可再设：`$env:HF_HUB_DOWNLOAD_TIMEOUT="600"` 后重启。

### SAM 点击后「推理失败」

- 弹窗请展开 **「显示详细信息」** 查看 Traceback。已做的兼容包括：`original_sizes` 留在 CPU、大图自动按最长边缩放到 2048 再推理、多 mask 失败时自动改单 mask、半精度 mask 先转 float 再后处理。
- 若仍 OOM 或异常，可尝试（PowerShell）：`$env:SLICETOOL_SAM_MAX_SIDE="1536"` 再启动程序，以减小推理分辨率。

## 输出文件

| 文件 | 说明 |
|------|------|
| `atlas.png` | 所有元素拼成的一张 RGBA 图集（**透明通道按前景 mask 形状**） |
| `atlas.json` | 每个元素在图集与原图中的矩形坐标（`version: 2`，`masked: true` 表示使用不规则 alpha；可选 `label` / `label_score`） |
| `elements/elem_XXX.png` | **小图**（单元素 PNG，RGBA） |
| `background.png` | 按前景 mask 膨胀后 inpaint 的近似背景 |

**从 elements 更新图集**：在曾导出过的目录中选侧栏「从 elements 更新图集…」，需有 `atlas.json` 与 `elements/` 下全部 `elem_XXX.png`。不会自动重算 `background.png`。

### 说明

- `background.png` 是算法修复结果，并非设计源文件中的「真实背景层」。
