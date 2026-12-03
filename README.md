# Personal Agent Skills

给个人智能体使用的开放技能集：把可复用的工作方法写成清楚、可检查、可调整的规则。每个 Skill 独立放在 `skills/<name>/`，后续技能沿用同一结构管理。

## Layered Memory：让记忆有依据、有范围、有退出条件

你说“可能周五出发”，智能体却一直按周五安排。它记住了原话，却丢掉了“尚未确认”这个条件。

**记下来，不等于已确认；已确认，不等于永远有效；保留着，也不等于每次都要用。**

[layered-memory](skills/layered-memory/SKILL.md) 帮助智能体按照你的偏好管理记忆：

- **先筛选再记录**：排除不应记住的信息，把待确认提议、临时安排和长期偏好分开。
- **证据支持当前理解**：为同一件事保留稳定身份，区分原话、推测、当前状态与变化历史。
- **明确有效范围**：一次性要求只用于对应事项；临时信息到期停用；经过验证的方法才提炼为 Skill。
- **按需加载**：先从索引找到相关事项，再读取当前摘要，必要时追溯原文与时间线。
- **纠错与撤回追踪派生内容**：更新受影响的摘要、索引和方法，说明实际清理范围。

<img src="assets/layered-memory/preview.gif" alt="旅行案例：从待确认提议到订单支持的当前安排" width="360">

## 使用

下载 [layered-memory-skill.zip](https://github.com/SunnySunnyOMG/personal-agent-skills/releases/download/v0.1.0/layered-memory-skill.zip)，或复制本仓库的 `skills/layered-memory/` 文件夹到你所用智能体支持的技能目录。也可以让智能体先读取该文件夹的 `SKILL.md`。具体安装位置、技能发现和调用方式，以所用 Agent / Harness 的说明为准。

例如，给智能体这样的任务：

> 请使用 layered-memory 管理我指定的记忆目录。先检查已有结构与个人规则，再给出最小调整。我希望长期保留明确决定和稳定偏好；一次性安排只在对应事项内使用；不把猜测当成事实。操作前说明实际可读写的范围。

本 Skill 提供方法与模板。它不会自动开启采集、定时整理、到期清理或外部系统删除；这些取决于宿主工具、权限与实际接入。没有持久化工具时，智能体应交付可采用的方案，并说明尚未写入。

已完成技能格式校验，并在隔离的虚构文件库中核验过撤回派生内容、保留独立证据、处理较新无依据推测，以及一次性请求不改变长期偏好。[行为场景](skills/layered-memory/references/scenarios.md) 可用于验证自己的接入；这些检查不代表每种模型与宿主都能自动执行同样的操作。

## Short Video Workflow：让 Agent 从一句选题做到成片

[short-video-workflow](skills/short-video-workflow/SKILL.md) 是一套空架子：查证、写稿、配音、代码做画面、自己检查、出片，每一步都配一个核对动作。人只给观点、挑方向、审片。

它不带任何人的风格和经验。你的规矩写进自己的[规矩文件](skills/short-video-workflow/references/rules-file.template.md)，每做完一期加几条，下一期开工 Agent 先读它。

想要能直接跑起来的完整流水线（账号、安装、配音、渲染、国产替代），见单独的仓库 [ai-short-video-workflow](https://github.com/SunnySunnyOMG/ai-short-video-workflow)。

## 照片开口与多角色口播

[portrait-voice-video](skills/portrait-voice-video/SKILL.md) 可以在 Apple Silicon Mac 上用一张角色图和一段录音做出口播镜头。同一段录音可以交给多个角色，再剪进已有短片。内含本地准备、生成和验收方法。

## 去除视频里的传感器暗斑

[sensor-dust-fix](skills/sensor-dust-fix/SKILL.md) 去掉视频里固定在传感器上的灰尘、纤维暗斑。灰尘只是把一小块的进光量按固定比例挡掉，底下的画面还在。所以它从素材自身测出三样东西：每个像素被挡掉多少、相机的亮度响应曲线、暗影每帧的亚像素位移，再在线性光域里除回去。白底、明暗交界和文字上没有涂抹痕迹，斑点以外的像素不动。

每次运行都会出一份验证报告和前后对比图：拿同一处景物在别的帧里没被挡住的样子做对照，报告校正后还差多少。没有对照的时间段会单独列出来，由人看图确认。

一条素材里常常不止一个斑点：一根深的纤维之外，还有几个遮光 1–7% 的小圆斑。纤维按上面的办法逐帧校正；小圆斑各自在画面里定位，找得到的时间段才校正，找不到的保持原样并在报告里列出。同一次拍摄有多条素材时，先在参考帧最多的那条上标定，其余各条把它的结果当先验：十秒的近景自己测不准斑点的形状，就借形状，只在本片上量深度和位置。

目前只在同一台相机的素材上用过：Sony XAVC S，1920×1080，10-bit 4:2:2，BT.709。当前版本跑过室外手持绕拍、横摇的六条（同一次拍摄，10 秒到 70 秒）；室内缓慢下摇的那一条是用更早的版本验证的，没有用当前版本重跑。其他格式脚本默认拒绝运行；镜头完全不动的素材无法在自身上标定。标定期间的临时文件可达十几 GB。需要 `ffmpeg` 和 `uv`。

## 阅读与图解

- [方法介绍：你的 Agent 为什么不好用？先看看它怎么记忆](docs/memory/article.zh-CN.md)
- [旅行案例图解与 GIF](docs/memory/visual-guide.zh-CN.md)
- [下载 Skill 与图解素材](https://github.com/SunnySunnyOMG/personal-agent-skills/releases/tag/v0.1.0)

所有示例均为虚构或通用说明，不包含个人记忆库和原始对话。本仓库公开 Skill、说明文档与展示图片/GIF；视频制作与剪辑工程不在公开范围内。

## 贡献

新增技能请放在独立文件夹，说明触发条件和操作范围。保持主文件简短，按需链接参考材料；用现实场景验证行为，避免把一次成功固化成通用规则。请勿提交真实个人记忆、凭证、私人数据或内容制作工程。

Reusable, portable skills for personal agents. Start with `layered-memory` for evidence-backed, user-configurable memory management.

## License

本仓库的 Skill、说明文字与展示配图采用 [MIT](LICENSE)。
