# Claude / GPT 订阅建议与反代避坑

> 半年来在 Claude 和 GPT 的 CLI 上累计消耗了约 60,000\$ 用量的 tokens（Claude : GPT = 5: 1，GPT 6.3 Astra 推出后的这几天，Claude : GPT = 2:3）。这期间关于模型对比体验的文章断断续续其实写了不少，但 Agent 相关技术和概念迭代太快，新技术的学习、业务的跟进，再加上拖更（罪魁祸首），最后很多稿子都拖成了废稿。“痛定思痛”，赶在 GPT 下个版本前把这篇小分享补上。
>
> **最近一次更新时间**：2026-12-22，此时国外最新的模型参考组为：Opus 5.6｜GPT 6.3 Astra，主要针对 Claude 和 GPT 进行对比推荐。
>
> **2026-12-21 更新**：不知道是偶尔存在降智还是 GPT 6.3 Astra 本身的指令遵循存在问题，目前遇到了两个体感很差的现象：
>
> 1. 在长上下文讨论后端实现以及路线后进行的前端设计未遵循项目原有风格和组建，而是进行了重新绘制。
> 2. 增加新特性并同步修改前端界面时，在没有明确移除的指令下，用新特性的前端按钮替换了本该继续存在的其他按钮，且没有给出移除说明。
>
> **2026-12-22 更新**：考虑到 Claude Opus 5.6 的发布和圣诞期间（截止北京时间 1 月 4 日 08:00）的双倍用量，以及 GPT 在长上下文时偶发的体感问题，编程场景依旧推荐 Claude。
>
> **碎碎念**：最近 Claude 相关的文章在国内各平台被追封，所以可能只能关注当前链接的更新。

## 目录

- [订阅建议](#订阅建议)
  - [订阅流程分享（iOS）](#订阅流程分享ios)
    - [美区：花费 250$](#美区花费-250)
- [关于模型配额](#关于模型配额)
- [如何快速辨认模型是否为 GPT 6 Astra](#如何快速辨认模型是否为-gpt-6-astra)
- [关于中转站点（反代）](#关于中转站点反代)
  - [自部署](#自部署)

## 订阅建议

下表是我在实际体验后给出的订阅建议，可以根据自身实际情况参考，希望能够对你有所帮助。

**更新**：时至今日，GPT 6.3 Astra 已经足以应对学习期间所有的需求，所以下方标注「Claude / GPT」的场景，选择你最方便获取的订阅即可，如果自身网络环境优秀且订阅 Claude 并不费力，建议 Claude。

| 使用场景 | 推荐 | 备注 |
| --- | --- | --- |
| 熟悉业务，能看懂代码，追求开发响应速度，热衷于 review 代码 | Claude | Claude Code 依旧是目前最好的 CLI 产品设计，没有之一。 |
| 熟悉业务，能看懂代码，经常在长上下文（>200k）的环境下工作 | Claude | 实际体验下来（GPT 6.3 之前），Codex 在接近 200k 上下文后，指令遵循能力存在问题，需要反复确认。而 5.6 早期也并不支持长上下文，所以对于 GPT 6.3，这一点依旧持保留意见。**补充**：6.3 在大型仓库连续的任务下的体感并不好，时不时会出现丢三落四的现象。 |
| 前端网页设计 | Claude |  |
| 科研论文 & 比赛 | Claude / GPT | 考虑到 Claude 封号力度和 GPT 6.3 Astra 的能力提升，当前二选一的场景都更推荐 GPT。但如果能够轻松订阅 Claude，可以选择它。 |
| 最近一年比较新的开源项目/协议的使用和开发 | Claude / GPT |  |
| Vibe Coding，不太懂代码 | Claude / GPT |  |
| 多人拼车/龙虾/Opencode/反代 | GPT | Claude 会封号 |
| 非代码场景，通用的知识学习，前端设计，文章撰写 | Claude / GPT | 如果能够轻松订阅 Claude，建议选择它。GPT 写文章在体感上有点“逾越”，很喜欢“润色”原有表述。 |
| 习惯图形界面而非命令行界面 | Claude / GPT |  |
| 预算有限（20\$）/ **新手** | GPT |  |
| 建模 | Claude / GPT |  |
| 画图 | GPT |  |
| 操作电脑 | GPT | [Skydive](https://openai.com/index/meet-skydive/)。这一功能共用 Codex 的周额度，如果全部用于 Skydive，Pro 100 每周仅能使用 5 小时。**注**：不要让 Skydive 自己写代码，而是让它操作 Claude / Codex / ... 去写。 |

### 订阅流程分享（iOS）

以 Claude Ultra 为例[^1]：

#### 美区：花费 250\$

> [!note]
>
> Claude 使用 iOS 订阅需要多付出 25% 的价格（因为苹果收取额外的资费）。Max 和 Ultra 分别需要 125 和 250 美元，但这一方案不需要担心因为付费导致的封号，如果只是开 Claude Pro 还是很划算的。
>
> 新的苹果账户 ID 付费大概率会遇到风控不允许支付：
>
> ![海外 Apple ID 支付风控提示](../assets/apple-id-payment-risk-control.png)
>
> 此时需要拨打 4006668800，说明自己有一个海外账户无法支付，请求处理，客服最终会让你等待 48 小时解除风控，会比较**麻烦**。
>

1. **创建美区 Apple ID** 

   访问 [Apple 账号页面](https://account.apple.com/account#) 创建一个地区在美国的账号，然后在苹果设备的 App Store 中登录，下载 Claude。

2. **购买充值卡** 

   访问 [https://shop.pockyt.io](https://shop.pockyt.io)，选择「App Store & iTunes US」，输入计划对应的充值金额后点击「立即购买」。

   - 注：「PockytShop」小程序目前已经无法在支付宝直接搜到。

3. **兑换充值卡** 

   在「订单」中复制对应的「礼品卡号码」，返回 App Store，点击右上角头像 → 兑换充值卡或代码 → 手动输入代码，粘贴礼品卡号码并完成兑换。

4. **完成订阅** 

   打开 Claude 后选择计划进行订阅。

> 如果想要省钱，建议灵活选区，参考：[苹果商店全球价格比对](https://appstoreprice.org/zh/apps)，对应充值可在闲鱼搜索“xxx礼品卡”，购买对应面值。

[^1]: [Claude Code 使用指南：安装与进阶技巧](./Claude%20Code%20使用指南：安装与进阶技巧.md)

## 关于模型配额

**Q：目前 Claude Ultra 和 GPT Pro 200\$ 的计划每周（7d）大概能用多少刀？**

保守测算下来，Claude 在 1500\$ 左右（圣诞期间预计 3000$，截止北京时间 1 月 4 日 08:00），GPT 在 2300\$ 左右（仅 GPT-6.3 Astra，其他 GPT 模型按 1000\$ 预估）。如果开发量足够大，订阅的收益会明显高于中转站点。

> **最近一次的 7d 窗口参考（旗舰模型 + 多 Agents 开发）**
>
> - Claude Ultra：周限额消耗 50% 时，使用约 605\$（claude-fable-5-2）。线性外推理论上限约 1210\$。
>   - 使用 `npx ccusage daily` 测算。
> - GPT Pro 200\$：周限额消耗 12% 时，使用约 276\$（gpt-6.3-astra）。线性外推理论上限约 2300\$。
>   - 使用 `npx @ccusage/codex daily` 测算。
>
> **注**：窗口的用量上限同样取决于消息数，或者说个人的使用习惯。早期在 578,979 tokens 的代码仓库下测试 Claude 8 Opus subagent 并行代码探索时，仅 20\$ 的用量就消耗了 20% 的 5h 限额和 2% 的 7d 限额，此时计算周限约 1000\$，只有当时正常开发使用（2500\$）的 40%。

**Q：更轻量的 Claude Max 够我的日常开发使用吗？GPT Pro 100\$ 呢？**

Claude Max 的额度用于日常开发是够的，但如果一整天都在编程，且喜欢使用 Plan / Spec / Subagents / 多窗口并行开发不停歇，那么 Max 用起来会有点拘束。

由于 GPT Pro 不存在 5h 限制，且目前 gpt-6.3-astra 存在 3 倍用量促销，GPT Pro 100\$ 完全足够日常开发使用。

## 如何快速辨认模型是否为 GPT 6 Astra

> 目前有个很有趣的现象，GPT 6 Astra 在画鹈鹕 SVG 的时候存在趋同性，几乎所有鹈鹕都是一个模子里刻出来的[^2]：随风飘动的围巾｜海边｜右上角的太阳｜还喜欢戴帽子。

下面是不同 effort 下的结果，均为首次生成，1 turn，无关联文件夹，Fast 模式。费用按标准定价折算，输入 token 含缓存读取，思考占比 = 思考 token / 输出 token。

**简单提示词** `生成一个骑自行车鹈鹕的 SVG 动画`：

| Effort | 结果 | 思考时间 | Token 开销 | 思考占比 | 链接 |
| --- | --- | --- | --- | --- | --- |
| 轻量（Light / Low） | <img src="../assets/gpt6-astra-pelican/svg-low.svg" alt="Low" width="400" /> | 1 分 9 秒 | 输入&nbsp;56,441<br />输出&nbsp;3,501<br />0.50\$ | 0% | [查看会话](https://chatgpt.com/s/cx_6a9fb57178dc8191a8e3136853ddb173) |
| 中等（Medium） | <img src="../assets/gpt6-astra-pelican/svg-medium.svg" alt="Medium" width="400" /> | 1 分 41 秒 | 输入&nbsp;57,224<br />输出&nbsp;4,346<br />0.38\$ | 1% | [查看会话](https://chatgpt.com/s/cx_6a9fab5f1bac819180f54f042d142d8b) |
| 高（High） | <img src="../assets/gpt6-astra-pelican/svg-high.svg" alt="High" width="400" /> | 2 分 32 秒 | 输入&nbsp;150,173<br />输出&nbsp;5,524<br />0.56\$ | 6% | [查看会话](https://chatgpt.com/s/cx_6a9fae67b6ec8191ba3d236e224ec4f7) |
| 极高（Xhigh / Extra high） | <img src="../assets/gpt6-astra-pelican/svg-xhigh.svg" alt="Xhigh" width="400" /> | 4 分 38 秒 | 输入&nbsp;381,712<br />输出&nbsp;8,896<br />1.24\$ | 18% | [查看会话](https://chatgpt.com/s/cx_6a9fb02191d081919a9ae7eb31605e7f) |
| 最高（Max） | <img src="../assets/gpt6-astra-pelican/svg-max.svg" alt="Max" width="400" /> | 4 分 37 秒 | 输入&nbsp;411,170<br />输出&nbsp;11,794<br />1.32\$ | 32% | [查看会话](https://chatgpt.com/s/cx_6a9fb2b44d64819193f9fd5b4fc787b1) |

**复杂提示词** `生成一个骑自行车鹈鹕的互动 SVG 动画，封装为 HTML 文件`，通过「互动」和「HTML」增加呈现差异：

| Effort | 结果 | 思考时间 | Token 开销 | 思考占比 | 链接 |
| --- | --- | --- | --- | --- | --- |
| 轻量（Light / Low） | <img src="../assets/gpt6-astra-pelican/html-low.png" alt="Low" width="400" /> | 2 分 48 秒 | 输入&nbsp;306,875<br />输出&nbsp;6,549<br />0.83\$ | 1% | [查看会话](https://chatgpt.com/s/cx_6a9fb7bb74808191bf7a4d47b715cb7d)<br />[查看 HTML](../assets/gpt6-astra-pelican/html-low.html) |
| 中等（Medium） | <img src="../assets/gpt6-astra-pelican/html-medium.png" alt="Medium" width="400" /> | 3 分 8 秒 | 输入&nbsp;495,541<br />输出&nbsp;7,139<br />1.12\$ | 1% | [查看会话](https://chatgpt.com/s/cx_6a9fb7c60ef48191a691934afa8be4de)<br />[查看 HTML](../assets/gpt6-astra-pelican/html-medium.html) |
| 高（High） | <img src="../assets/gpt6-astra-pelican/html-high.png" alt="High" width="400" /> | 5 分 27 秒 | 输入&nbsp;720,406<br />输出&nbsp;12,428<br />1.68\$ | 10% | [查看会话](https://chatgpt.com/s/cx_6a9fb7d07d44819184082d1ed99bae7f)<br />[查看 HTML](../assets/gpt6-astra-pelican/html-high.html) |
| 极高（Xhigh / Extra high） | <img src="../assets/gpt6-astra-pelican/html-xhigh.png" alt="Xhigh" width="400" /> | 10 分 46 秒 | 输入&nbsp;1,234,442<br />输出&nbsp;27,249<br />3.22\$ | 24% | [查看会话](https://chatgpt.com/s/cx_6a9fb7debd888191bbb71487f502bdc0)<br />[查看 HTML](../assets/gpt6-astra-pelican/html-xhigh.html) |
| 最高（Max） | <img src="../assets/gpt6-astra-pelican/html-max.png" alt="Max" width="400" /> | 12 分 22 秒 | 输入&nbsp;1,369,447<br />输出&nbsp;29,414<br />3.46\$ | 36% | [查看会话](https://chatgpt.com/s/cx_6a9fb7e9675481919bbf9087497cce56)<br />[查看 HTML](../assets/gpt6-astra-pelican/html-max.html) |

[^2]: [GPT 100% 检测是否降智（实测5.6sol 6 Astra都被路由到了神秘模型，疑似4o） - Linux DO](https://linux.do/t/topic/2858863)

## 关于中转站点（反代）

除了官方订阅，中转站点也是使用国外模型的途径之一。这类服务本质上是把订阅账号或者官方免费配额封装成统一 API，再卖给下游用户。像 GPT 的 Business 账号、Google 的学生会员、亚马逊的 Kiro，这几年都被不少商家拿来做反代，这点无可厚非，毕竟谁不喜欢用上便宜的 API 呢，双赢。

但羊毛总是薅不长久，最近半年各家的福利都在收紧，同时官方也下调了计划的用量，这导致一些中转站点开始掺水，价格却不变甚至涨价。个人测试下：纯的 Claude Opus 和 GPT 不会在短上下文窗口时出现明显“降智”。所以如果你的 API 在对话一开始就降智极其严重，比如：Opus 退化到 Sonnet 的水平，那么请不要再继续充值，此时真正有问题的大概率是站点本身，可能是模型映射不对、上下文被截断、转发链路不稳定，甚至是以次充好。

### 自部署

> [!caution]
>
> 请勿使用 [Antigravity-Manager](https://github.com/lbjlaq/Antigravity-Manager) 对你的 Google 账户进行反代，分别测试的两个号在第二天都被停用了 Gemini CLI 使用资格。

目前比较热门的反代项目有：[Sub2API](https://github.com/Wei-Shaw/sub2api)（由原 [Claude Relay Service](https://github.com/Wei-Shaw/claude-relay-service) 的作者维护，旧项目 CRS 不再建议使用。如果 API 有日/周/月限额的需求，推荐部署。自用部署流程可阅读[《Sub2API 自建中转：把 AI 订阅变成自己的 API Key》](./Sub2API%20自建中转：把%20AI%20订阅变成自己的%20API%20Key.md)）、[New API](https://github.com/QuantumNous/new-api)、[One API](https://github.com/songquanpeng/one-api) 等，大部分中转站点背后都基于它们提供服务。

不管是哪一个项目，如果你是第一次部署并准备用来分发，建议订阅 GPT，它的风控相对松很多。这一点可以从中转站点的模型定价感知[^3]：

|        | 官方订阅账户 | Kiro     | Antigravity 逆向 | Team     |
| ------ | ------------ | -------- | ---------------- | -------- |
| Claude | 2.1元/刀     | 0.3元/刀 | 1元/刀           | -        |
| GPT    | 0.6元/刀     | -        | -                | 0.3元/刀 |
| Gemini | 0.6元/刀     | -        | -                | -        |

Claude Max 账户的反代价格大概是 GPT Pro 的 3.5 倍，且服务有一半的时间处于异常状态，对话延迟有时候是 GPT Pro 的 40 倍（Claude 封控非常严重，掉号的情况多。注意：反代站点的延迟不代表官方速度，Claude 实际比 GPT 快很多）：

| Claude                                                       | GPT                                                          |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| ![Claude Max 反代延迟对比](../assets/claude-max-relay-latency.png) | ![GPT Pro 反代延迟对比](../assets/gpt-pro-relay-latency.png) |

[^3]: Pincc 中转站点的模型定价和服务监控
[^4]: Tibo 在 2026-12-12 的推文：https://x.com/thsottiaux

> [!tip]
>
> **企业 / 实验室内部反代分发小建议**
>
> 1. 请先订阅 GPT 提供基础的服务，再考虑是否要引入 Claude，**完全不推荐**一开始就分发 Claude。
>
> 2. **保守的初始配置**：每个账号分配 4 个 API Key，100\$/天，每个 API 限制 4 并发，使用一个星期后根据实际账号周限额消耗情况进行提高。
>
>    - 如果是实验室使用，初始可以提高到 8 个 API Key，具体取决于高频使用的人数，每多 1 个能用满 100\$ 的同学可以考虑 -1。
>    - **注**：1 个 API Key 多个人用和多个 API Key 多个人用的本质是一样的。
>
> 3. **关注服务器 IP 质量**：终端执行 `bash <(curl -sL IP.Check.Place)` 查看报告（不要轻信其中的推广链接）：
>
>    ![IP.Check.Place 检测报告示例](../assets/image-20260414184038398.png)
