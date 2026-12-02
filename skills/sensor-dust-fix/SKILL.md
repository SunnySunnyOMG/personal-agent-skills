---
name: sensor-dust-fix
description: 仅手动触发（/sensor-dust-fix）。去除视频里固定在传感器上的灰尘、纤维暗斑：按实测的遮挡比例把亮度除回去，而不是涂抹修补，所以白底、明暗交界、文字上都不留痕迹。
---

# 去除传感器暗斑

## 原理和分工

灰尘或纤维落在传感器前，只是把那一小块的进光量按固定比例挡掉，底下的画面信息还在。所以做法是测出每个像素被挡掉多少，在线性光域里除回去。涂抹、克隆、内容填充在文字和明暗交界处一定露馅，这里不用。

计算全部在 `scripts/dustfix.py` 里，是确定性的。你的工作只有三处判断：

1. 看检测图，决定哪些是真斑点。
2. 读验证报告，决定结果能不能交付。
3. 报告有问题时找原因。

不要自己重写算法，也不要在成功路径上加额外的检查步骤。报告是 `PASS` 就交付。

## 能处理什么

脚本只在一条素材上验证过：Sony XAVC S，1920×1080，10-bit 4:2:2，BT.709 限制范围，逐行扫描，手持下摇镜头，全程光圈不变。源格式不同（包括隔行素材）它会拒绝运行，除非加 `--force`。加了 `--force` 之后的结果没有先例可依，必须靠验证报告和对比图判断，并且明确告诉用户这是未验证的格式。

标定需要镜头有平移或俯仰（几十像素以上）。锁定机位的素材无法在自身上标定。

## 流程

工作目录会产生 1–3 GB 中间文件，放在会话的临时目录里，不要放进用户的素材文件夹。profile 目录很小，要保留的话放到持久位置。

需要 `ffmpeg`、`ffprobe` 和 `uv`（脚本的 Python 依赖由 uv 按脚本头部自动安装）。`D` 指向本技能目录下的脚本，下面按装在 `~/.agents/skills` 写，装在别处就换成实际路径：

```bash
D=~/.agents/skills/sensor-dust-fix/scripts/dustfix.py
```

### 1. 检测

```bash
uv run --script $D detect VIDEO --work WORK
```

输出 `WORK/detect_map.png` 和一个候选列表。**读这张图**，不要只信列表：图上黑色、边界清楚、形状紧凑的团块是斑点；竖条或横条纹理是镜头运动把场景拖出来的，不是斑点。候选列表的排序不可靠，淡的斑点经常不在里面。

如果返回 `insufficient camera motion`，这条素材无法标定，停下来告诉用户。

拿不准某个候选是不是斑点时，先问用户他看到的斑在哪，或者直接把它作为种子交给下一步：标定在那个位置测不到遮挡会报错，不会硬造一个出来。

### 2. 标定

```bash
uv run --script $D calibrate VIDEO --work WORK --profile PROFILE --spot X,Y,R [--spot X,Y,R ...]
```

每个 `--spot` 是画在斑点上的一个圆（像素坐标和半径）。不需要精确：脚本会自己找出暗影的真实范围，它可能比你看到的大得多。

读输出的 JSON：

- `spots[].extent` 和 `attenuation_pct_midtone`：暗影的范围和中间调下的遮挡百分比。
- `curve.fitted`：为 `false` 时响应曲线没测出来（斑点太浅），用的是默认曲线。浅斑点影响不大，但要在交付时说明。
- `track.frames_measured_x/_y`：每个方向上漂移被实测到的帧数。少的那个方向用的是插值。
- `warnings`：原样转述给用户。

所有斑点共用主斑点（最深的那个）测出的漂移轨迹。浅斑点对位移不敏感，这个假设在第一条素材上成立，但没有单独验证过。

### 3. 渲染

```bash
uv run --script $D apply VIDEO --work WORK --profile PROFILE -o OUTPUT
```

输出放在源文件旁边，另起文件名，不覆盖原片。输出是 H.264 10-bit 4:2:2，音频原样复制，时间码保留。相机的逐帧元数据轨（Sony 的 rtmd）不保留，交付时说一句。

### 4. 验证

```bash
uv run --script $D verify VIDEO --work WORK --profile PROFILE --output OUTPUT
```

- `verdict: PASS`：交付。
- `PASS_WITH_UNVERIFIED_PARTS`：`unverified` 里列出的时间段没有客观对照。读 `sheets` 里的对比图（每行四格：原片、校正后、原片拉伸对比度、校正后拉伸对比度），重点看那些时间段。看不出痕迹就交付，并告诉用户哪些时间段是目视确认的。
- `FLAGGED`：读 [references/troubleshooting.md](references/troubleshooting.md)，按 `flags` 的内容找原因。不要带着 flag 交付，也不要靠反复重跑碰运气：同样的输入结果是一样的。

`encode` 是成片与“应有画面”的整帧比较：`bias_dark_mid_high` 是暗部、中间调、高光三段的平均偏移，正常压缩下接近 0；`max_luma` 应等于 `intended_max_luma`。这一项被 flag 说明编码环节改了色彩，成片不能交付。

`segments[].after_core` 是校正后暗影最深处相对"同一景物未被遮挡时"的残差，单位是 10-bit 码值；`noise_floor` 是斑点外同一统计量的大小，也就是这种测量本身的误差。残差落在噪声底的量级内就是测不出差别。

### 5. 交付

告诉用户：输出文件在哪；每个斑点的范围和遮挡程度；验证结论；哪些部分是目视确认而非客观验证；没保留元数据轨。附上一张对比图。

## 套用到别的素材（未验证）

灰尘在传感器上，理论上同一次拍摄、同一光圈、同一画面风格的其他素材可以直接套用 profile：

```bash
uv run --script $D apply OTHER_VIDEO --work WORK --profile PROFILE -o OUTPUT
```

这时漂移只靠单帧平滑度跟踪，`verify` 没有客观对照，只能出对比图。这条路径的代码跑通过，但"跨素材模板不变"这个前提没有用第二条素材验证过。用的时候明确告诉用户这是实验性的，并且一定要看对比图。光圈不同、变过焦或换过镜头的素材不要套用：暗影的虚实取决于光圈，位置取决于镜头出瞳。

## 收尾

用户确认结果后，删除工作目录。profile 是否保留问用户。
