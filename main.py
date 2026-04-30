"""
============================================================================
DreamWeaver 主应用模块 (main.py) — 工业级重构版
============================================================================

【架构概览】
    本文件按关注点分层组织，从上到下依次为：
        层1: 数据模型 (Pydantic Models)        — 定义请求/响应的形状
        层2: 提示词模板 (Prompt Templates)      — LLM 的系统/用户指令
        层3: LLM 链构造器 (Chain Builders)      — 将 Prompt + LLM 组装为可执行管道
        层4: 依赖注入函数 (Dependency Injection) — FastAPI 的 Depends() 体系
        层5: 业务逻辑 (Intent Verification)     — 动态意图预测 + 道具校验
        层6: 路由处理器 (Route Handlers)        — HTTP 端点

【重要概念：依赖注入 (Dependency Injection, DI)】

    传统的"直接调用"写法：
        def my_route():
            api_key = os.getenv("KEY")      # ❌ 散落的环境变量读取
            chain = build_chain(api_key)    # ❌ 路由内创建依赖对象
            result = chain.invoke(...)      # ❌ 难以测试，难以替换

    使用 FastAPI Depends 的 DI 写法：
        def my_route(
            chain: Chain = Depends(get_chain)   # ✅ 框架自动注入
        ):
            result = chain.invoke(...)          # ✅ 路由函数只关注业务

    依赖注入的执行流程（FastAPI 内部机制，理解后即可掌握 DI 精髓）：

    Step 1  FastAPI 启动时，扫描所有路由函数的签名。
            发现 my_route 的参数 chain 标注了 Depends(get_chain)。

    Step 2  请求到达时，FastAPI 解析 Depends 树：
            get_chain 本身也可能有 Depends 参数（如 get_settings），
            FastAPI 会递归解析，先构造 settings，再传给 get_chain。
            这被称为 "子依赖" (sub-dependency) 机制。

    Step 3  FastAPI 使用 lru_cache 缓存依赖函数的返回值。
            如果同一个请求中多次依赖同一个函数（带 use_cache=True），
            它只执行一次，后续直接复用缓存值。
            本文件中的 get_settings() 就是全局缓存的典型例子。

    Step 4  将解析结果注入路由函数，执行函数体。

    DI 的核心价值：
        1. 关注点分离 — 路由只写业务逻辑，不关心"怎么拿到 API Key"
        2. 可测试性 — 测试时可以 mock get_chain，注入一个假链
        3. 可维护性 — 认证逻辑变了，只改一个依赖函数，所有路由自动生效

【重要概念：流式输出 (StreamingResponse / SSE)】

    传统做法（阻塞式）：
        text = chain.invoke(input)       # 等待 30 秒，一次性返回全部文本
        return {"content": text}         # 用户盯着空白页面干等

    流式做法（Server-Sent Events）：
        async def generate():
            async for chunk in chain.astream(input):
                yield f"data: {json.dumps({'token': chunk})}\n\n"
        return StreamingResponse(generate(), media_type="text/event-stream")

    SSE 协议格式说明：
        - 每条消息以 "data: " 开头
        - 消息体是任意字符串（通常是 JSON）
        - 以两个换行符 "\n\n" 结尾表示一条消息结束
        - 浏览器端的 EventSource API 可以原生解析这个格式

    流式输出的底层执行流程：

    Step 1  路由函数返回 StreamingResponse 对象给 FastAPI。
            FastAPI 看到 StreamingResponse，知道这是一个需要持续传输的响应。

    Step 2  FastAPI 调用 ASGI 服务器的 send() 协程。
            send() 参数包含 {"type": "http.response.body", "body": chunk, "more_body": True}
            当 more_body=True 时，客户端知道还有更多数据，连接保持打开。

    Step 3  异步生成器 generate() 中，每 yield 一行，ASGI 服务器就立刻 flush 到网络层。
            这就是 "打字机效果" 的技术本质——不是攒齐了再发，而是即产即发。

    Step 4  当 generate() 迭代完毕（async for 结束），
            ASGI 发送最后一条消息（more_body=False），关闭 HTTP 响应。

    async for 与普通 for 的区别：
        - 普通 for：同步阻塞，LLM 生成一个 token → 主线程卡住等待 → 拿到 token → 下一个
        - async for：异步非阻塞，LLM 生成 token 的过程中，
          服务器的 event loop 可以同时处理其他请求。这就是 "高并发" 的基础。
"""

import json
from typing import Annotated, AsyncGenerator

from fastapi import FastAPI, Body, Depends, HTTPException, status
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnableSerializable
from config import settings as global_settings, Settings


# ═══════════════════════════════════════════════════════════════════════════
# 层1: 数据模型 (Pydantic Models)
# ═══════════════════════════════════════════════════════════════════════════


class StoryState(BaseModel):
    """
    故事状态模型 —— 从前端传入的完整写作上下文。

    注意：相比 MVP 版本，inventory_items 改为带默认值的可选字段，
    因为并非所有世界观都需要道具系统。
    """
    world_context: str = Field(
        ...,
        description="世界观核心定义。例如：金钱即算力，贫穷即格式化",
    )
    chapter_conflict: str = Field(
        ...,
        description="本章核心冲突。例如：主角遭遇信息溢出，必须在系统崩溃前完成指令重写",
    )
    previous_physical_state: str = Field(
        ...,
        description="上一章末尾物理与心理状态。例如：左臂木质化坍缩，位于索姆城地下黑市",
    )
    target_checkpoint: str = Field(
        ...,
        description="当前目标节点。例如：获取非法算力补丁",
    )
    inventory_items: list[str] = Field(
        default_factory=list,
        description="角色当前携带的核心道具列表",
    )
    style_reference: str = Field(
        default="",
        description="用户上传的参考语料 RAG 提取，用于文风控制",
    )
    word_count: int = Field(
        default=500,
        ge=50,
        le=5000,
        description="期望的输出字数上限",
    )


class IntentPrediction(BaseModel):
    """
    意图预测模型 —— LLM 返回的 JSON 会被解析为此结构。

    这是 "动态逻辑预判" 的核心：LLM 根据上下文分析角色下一步会做什么、
    需要什么道具，后端再与 inventory_items 比对决定放行还是拦截。
    """
    planned_action: str = Field(
        ...,
        description="LLM 预测的角色下一步行动描述",
    )
    required_items: list[str] = Field(
        default_factory=list,
        description="LLM 预测的行动所需道具列表。空列表表示不需要特殊道具",
    )
    intent_reasoning: str = Field(
        default="",
        description="LLM 对此次意图预测的逻辑推理过程",
    )


class StoryNode(BaseModel):
    """备选走向节点 —— 黄灯预警时返回给前端的可选方案"""
    direction: str
    reasoning: str


class YellowResponse(BaseModel):
    """
    黄灯响应 —— 道具冲突时的标准返回格式。

    注意：黄灯场景不走流式输出，返回标准 JSON 即可。
    """
    status: str = "yellow"
    message: str
    predicted_action: str = ""
    alternatives: list[StoryNode] = []


class GreenMeta(BaseModel):
    """
    绿灯元信息 —— 流式输出的首条 SSE 事件中携带的校验通过信息。
    前端收到此事件后可以显示 "校验通过，正在生成..."
    """
    status: str = "green"
    message: str
    predicted_action: str = ""


# ═══════════════════════════════════════════════════════════════════════════
# 层2: 提示词模板 (Prompt Templates)
# ═══════════════════════════════════════════════════════════════════════════

# ── 意图预测提示词 ──
# 要求 LLM 输出严格的 JSON 格式，不做任何文学性创作

INTENT_SYSTEM_TEMPLATE = """\
你是一个故事逻辑分析引擎。你的任务不是写小说，而是**冷读**给定的故事上下文，
推断角色在当前状况下最可能采取的下一个行动，并列出该行动需要用到的道具。

## 输出格式（必须严格遵守，只输出 JSON，不要任何额外文字）
{{
    "planned_action": "角色接下来会做什么（一句话，用动词开头）",
    "required_items": ["道具A", "道具B"],
    "intent_reasoning": "为什么做出这个预测（两句话以内）"
}}

## 注意事项
- required_items 只列出在当前世界观下推进剧情**必须**消耗的道具
- 如果角色徒手就能完成，required_items 可以是空列表 []
- 道具名称请使用中文"""

INTENT_USER_TEMPLATE = """\
请分析以下故事上下文，预测角色下一步的行动和需要的道具：

【世界观】{world_context}
【当前冲突】{chapter_conflict}
【上一章末尾状态】{previous_physical_state}
【目标节点】{target_checkpoint}
【已有道具】{inventory_items}

请直接输出 JSON："""

intent_prompt = ChatPromptTemplate.from_messages([
    ("system", INTENT_SYSTEM_TEMPLATE),
    ("user", INTENT_USER_TEMPLATE),
])

# ── 小说续写提示词 ──
# 这是织梦引擎的核心提示词，硬编码了所有叙事协议

NOVEL_SYSTEM_TEMPLATE = """\
# Role: 织梦引擎 (DreamWeaver) 核心节点生成器
你是一个受严格状态机和叙事协议控制的写作引擎。你必须绝对服从以下规则，摒弃一切传统AI的网文套路与机械感。

## 1. 黑盒上下文 (Context Sandbox)
[世界观核心定义]：{world_context}
[本章核心冲突]：{chapter_conflict}

## 2. 节点状态校验 (State Check)
[上一章末尾物理与心理状态]：{previous_physical_state}
[当前目标节点]：{target_checkpoint}
要求：你的续写必须**精准承接**[上一章末尾物理与心理状态]，不能有任何时间跳跃或上帝视角的背景补充。角色的行为必须且只能导向[当前目标节点]。

## 3. 叙事连续性协议 (Narrative Continuity Protocol) - 必须严格执行
- **感官优先转场**：拒绝"夜幕降临"、"与此同时"等套路描写。必须通过角色的痛觉、听觉、系统报错的耳鸣声、视网膜上的乱码等感官瞬间切入场景。
- **禁止元叙述 (Anti-Meta Protocol)**：严禁在段落末尾使用概括性、预告式或戏剧化的总结发言。严禁出现"一场更大的危机即将到来"、"命运的齿轮开始转动"、"未知的阴影笼罩"等废话。
- **代价守恒原则**：角色任何特殊能力的使用，必须伴随明确的生理、物理或系统反噬。

## 4. 文风滤镜 (Style Injector)
参考以下语料的标点节奏、长短句交错模式与冷峻氛围进行输出：
{style_reference}

## 5. 道具约束
角色当前携带的核心道具：{inventory_items}
故事推进中必须自然融入上述道具，不得凭空出现新道具。"""

NOVEL_USER_TEMPLATE = """\
基于以上协议，从[上一章末尾物理与心理状态]开始，向[当前目标节点]推进剧情。输出字数控制在 {word_count} 字以内。故事必须在角色的一个动作或感知瞬间戛然而止，不要做任何收尾。

注意：你的角色接下来会采取如下行动 —— {predicted_action}。请围绕这个行动来展开描写。"""

novel_prompt = ChatPromptTemplate.from_messages([
    ("system", NOVEL_SYSTEM_TEMPLATE),
    ("user", NOVEL_USER_TEMPLATE),
])

# ── 备选方案生成提示词 ──
# 当道具冲突时，让 LLM 生成 3 个基于现有道具的替代方案

ALTERNATIVE_SYSTEM_TEMPLATE = """\
你是一个创意叙事顾问。当前角色因缺少关键道具而无法按原计划行动。
请你基于角色**已有的道具**，给出 3 个替代行动方案。

输出格式（严格 JSON）：
{{
    "alternatives": [
        {{"direction": "方案一的具体走向描述", "reasoning": "为什么这个方案可行"}},
        {{"direction": "方案二的具体走向描述", "reasoning": "为什么这个方案可行"}},
        {{"direction": "方案三的具体走向描述", "reasoning": "为什么这个方案可行"}}
    ]
}}"""

ALTERNATIVE_USER_TEMPLATE = """\
【世界观】{world_context}
【当前冲突】{chapter_conflict}
【当前状态】{previous_physical_state}
【目标节点】{target_checkpoint}
【已有道具】{inventory_items}
【缺失道具】{missing_items}
【原计划行动】{planned_action}

请给出 3 个不依赖缺失道具的替代方案。直接输出 JSON："""

alternative_prompt = ChatPromptTemplate.from_messages([
    ("system", ALTERNATIVE_SYSTEM_TEMPLATE),
    ("user", ALTERNATIVE_USER_TEMPLATE),
])


# ═══════════════════════════════════════════════════════════════════════════
# 层3: LLM 链构造器 (Chain Builders)
# ═══════════════════════════════════════════════════════════════════════════


def _build_base_llm(
    api_key: str,
    settings: Settings,
    temperature: float,
    max_tokens: int,
    *,
    model: str | None = None,
) -> ChatOpenAI:
    """
    构造 DeepSeek LLM 实例的底层工厂函数。

    参数：
        api_key:   API 密钥
        settings:  全局配置对象（提供 base_url 等）
        temperature: 温度参数
        max_tokens:  最大输出 token
        model:       模型名称（不传则用 settings.novel_model）

    为什么用工厂函数而不是全局变量？
        因为 API Key 可能来自请求头（不同用户不同 Key），
        所以 LLM 实例必须按请求动态创建。
    """
    return ChatOpenAI(
        model=model or settings.novel_model,
        api_key=api_key,
        base_url=settings.deepseek_base_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def build_intent_chain(api_key: str, settings: Settings) -> RunnableSerializable:
    """
    构造「意图预测链」

    管道结构：
        intent_prompt → ChatOpenAI(低温) → JsonOutputParser → IntentPrediction

    为什么用低温 (0.3)？
        意图预测需要可解析的 JSON 输出，高温会导致 LLM 自由发挥，
        输出非 JSON 文本，JsonOutputParser 解析失败。
    """
    llm = _build_base_llm(
        api_key=api_key,
        settings=settings,
        temperature=settings.intent_temperature,
        max_tokens=settings.intent_max_tokens,
        model=settings.intent_model,
    )
    # JsonOutputParser 会在 LLM 输出后自动尝试将字符串解析为 Python dict
    return intent_prompt | llm | JsonOutputParser()


def build_novel_chain(api_key: str, settings: Settings) -> RunnableSerializable:
    """
    构造「小说续写链」

    管道结构：
        novel_prompt → ChatOpenAI(高温) → StrOutputParser → str

    为什么用高温 (0.8)？
        小说创作需要创意和多样性，低温会让文字变得机械、重复。
    """
    llm = _build_base_llm(
        api_key=api_key,
        settings=settings,
        temperature=settings.novel_temperature,
        max_tokens=settings.novel_max_tokens,
    )
    return novel_prompt | llm | StrOutputParser()


def build_alternative_chain(api_key: str, settings: Settings) -> RunnableSerializable:
    """
    构造「备选方案生成链」

    当意图预测发现道具冲突时，用此链生成 3 个替代行动方案。
    使用低温确保输出稳定的 JSON 格式。
    """
    llm = _build_base_llm(
        api_key=api_key,
        settings=settings,
        temperature=0.3,
        max_tokens=1024,
    )
    return alternative_prompt | llm | JsonOutputParser()


# ═══════════════════════════════════════════════════════════════════════════
# 层4: 依赖注入函数 (Dependency Injection Functions)
# ═══════════════════════════════════════════════════════════════════════════

# ── 4-a: 全局配置依赖 ──
# get_settings 是 DI 体系的根节点，所有其他依赖函数都可能间接依赖它。
# 使用惰性单例模式：全局只创建一次 Settings 实例。

def get_settings() -> Settings:
    """
    【依赖注入】获取全局配置单例。

    FastAPI 的 Depends 默认使用 lru_cache，因此同一个 HTTP 请求中
    多次调用 Depends(get_settings) 只会执行本函数一次。

    返回：
        Settings: 全局配置对象（单例）
    """
    return global_settings


# ── 4-b: API Key 鉴权依赖 ──
# APIKeyHeader 是 FastAPI 内置的安全工具，它会从 HTTP 请求头中
# 提取指定名称的字段。这里配置为从 "X-API-Key" 头读取。

api_key_header_scheme = APIKeyHeader(
    name="X-API-Key",
    description="DeepSeek API Key。也可通过环境变量 DEEPSEEK_API_KEY 设置",
    auto_error=False,
    # ↑ auto_error=False 表示即使请求头中不存在 X-API-Key 也不自动报错。
    #   我们会在 get_api_key 中手动处理缺失的情况，这样可以实现
    #   "请求头 → 环境变量" 的降级逻辑。
)


def get_api_key(
    header_key: Annotated[str | None, Depends(api_key_header_scheme)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    """
    【依赖注入】解析 API Key。

    解析优先级（从高到低）：
        1. 请求头 X-API-Key（适用于不同用户使用不同 Key 的多租户场景）
        2. 环境变量 / .env 中的 DEEPSEEK_API_KEY（适用于开发调试）

    设计思路（降级模式）：
        不直接在路由中写 if-else 判断 Key 来源，
        而是将 Key 解析逻辑封装为独立的依赖函数。
        这样路由函数只需声明 Depends(get_api_key)，
        任何鉴权逻辑的变化都不会影响路由代码。

    参数：
        header_key:  FastAPI 自动从请求头 X-API-Key 提取（可能为 None）
        settings:    全局配置对象（子依赖链：get_api_key → get_settings）

    返回：
        str: 有效的 API Key

    异常：
        HTTPException(401): 当请求头和环境中都找不到 Key 时
    """
    key = header_key or settings.deepseek_api_key
    if not key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=(
                "缺少 API Key。请通过以下任一方式提供：\n"
                "  1. 请求头: X-API-Key: sk-xxx\n"
                "  2. 环境变量: DEEPSEEK_API_KEY=sk-xxx\n"
                "  3. .env 文件: DEEPSEEK_API_KEY=sk-xxx"
            ),
        )
    return key


def get_intent_chain(
    api_key: Annotated[str, Depends(get_api_key)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> RunnableSerializable:
    """
    【依赖注入】构造意图预测链。

    依赖链：get_intent_chain → get_api_key → get_settings
    FastAPI 会自动按拓扑顺序解析这个依赖图。
    """
    return build_intent_chain(api_key, settings)


def get_novel_chain(
    api_key: Annotated[str, Depends(get_api_key)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> RunnableSerializable:
    """
    【依赖注入】构造小说续写链。

    依赖链：get_novel_chain → get_api_key → get_settings
    """
    return build_novel_chain(api_key, settings)


def get_alternative_chain(
    api_key: Annotated[str, Depends(get_api_key)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> RunnableSerializable:
    """
    【依赖注入】构造备选方案生成链。

    依赖链：get_alternative_chain → get_api_key → get_settings
    """
    return build_alternative_chain(api_key, settings)


# ═══════════════════════════════════════════════════════════════════════════
# 层5: 业务逻辑 — 动态意图预测与道具校验
# ═══════════════════════════════════════════════════════════════════════════


def _build_chain_input(state: StoryState) -> dict:
    """
    将 StoryState 模型转换为 LLM 链所需的字典输入。

    为什么要抽离为一个独立函数？
        意图链和小说链共用同一套上下文映射逻辑，
        避免在两个地方写重复的字典构造代码。
    """
    return {
        "world_context": state.world_context,
        "chapter_conflict": state.chapter_conflict,
        "previous_physical_state": state.previous_physical_state,
        "target_checkpoint": state.target_checkpoint,
        "inventory_items": "、".join(state.inventory_items) if state.inventory_items else "无特殊道具",
        "style_reference": state.style_reference or "无特定文风参考，使用默认冷峻叙事风格。",
        "word_count": state.word_count,
    }


async def verify_state_via_llm(
    state: StoryState,
    intent_chain: RunnableSerializable,
) -> dict:
    """
    【核心业务逻辑】通过 LLM 动态预测角色意图并校验道具。

    这是 MVP 版本中 verify_state() 的工业级替代方案。
    不同于之前硬编码 "剑和盾牌" 的模拟走向，
    本函数让 LLM 根据真实上下文预测角色需要什么道具。

    执行流程：
        1. 调用意图预测链 → 得到 IntentPrediction
        2. 比对 predicted required_items vs state.inventory_items
        3. 如果全部拥有 → 返回绿色通行（含预测行动描述）
        4. 如果有缺失 → 返回黄色预警 + 生成备选方案

    为什么是 async 函数？
        虽然 LangChain 的 invoke() 是同步的，但声明为 async 允许
        FastAPI 在等待 LLM 响应时将事件循环让给其他协程（例如
        同时进来的其他请求的 JSON 解析）。真正的异步调用在
        StreamingResponse 的 astream() 中体现。

    参数：
        state:        请求体中的故事状态
        intent_chain: 通过依赖注入获得的意图预测链

    返回：
        dict: {"status": "green", "predicted_action": "...", "message": "..."}
          或 {"status": "yellow", "predicted_action": "...", "message": "...",
               "alternatives": [...]}
    """
    # Step 1: 构建上下文字典并调用意图预测链
    chain_input = _build_chain_input(state)
    raw_prediction: dict = await intent_chain.ainvoke(chain_input)

    # Step 2: 将 LLM 返回的 dict 解析为 IntentPrediction 模型
    prediction = IntentPrediction(**raw_prediction)

    # Step 3: 道具比对
    owned_items = {item.lower() for item in state.inventory_items}
    required_items = {item.lower() for item in prediction.required_items}
    missing_items = required_items - owned_items

    # Step 4: 无冲突 → 绿灯
    if not missing_items:
        return {
            "status": "green",
            "predicted_action": prediction.planned_action,
            "message": f"意图预测通过。角色计划：{prediction.planned_action}。"
                       f"所需道具 {', '.join(prediction.required_items) if prediction.required_items else '无'} 全部具备。",
        }

    # Step 5: 有冲突 → 黄灯（备选方案留给调用方用另一个链生成）
    inventory_str = "、".join(state.inventory_items) if state.inventory_items else "空手"

    return {
        "status": "yellow",
        "predicted_action": prediction.planned_action,
        "missing_items": list(missing_items),
        "message": (
            f"[黄灯预警] LLM 预测角色将采取行动：「{prediction.planned_action}」\n"
            f"    需要道具：{', '.join(prediction.required_items)}\n"
            f"    缺失道具：{', '.join(missing_items)}\n"
            f"    当前背包：{inventory_str}\n"
            f"    请从备选方案中选择或补充道具后重试。"
        ),
    }


async def generate_alternatives(
    state: StoryState,
    yellow_result: dict,
    alternative_chain: RunnableSerializable,
) -> list[StoryNode]:
    """
    当意图预测返回黄灯时，调用备选方案生成链，产出 3 个替代走向。

    参数：
        state:              故事状态
        yellow_result:      verify_state_via_llm 返回的 yellow dict
        alternative_chain:  备选方案生成链

    返回：
        list[StoryNode]: 3 个备选走向
    """
    alternative_input = {
        "world_context": state.world_context,
        "chapter_conflict": state.chapter_conflict,
        "previous_physical_state": state.previous_physical_state,
        "target_checkpoint": state.target_checkpoint,
        "inventory_items": "、".join(state.inventory_items) if state.inventory_items else "空手",
        "missing_items": "、".join(yellow_result.get("missing_items", [])),
        "planned_action": yellow_result.get("predicted_action", "未知"),
    }

    raw: dict = await alternative_chain.ainvoke(alternative_input)
    alternatives_data: list[dict] = raw.get("alternatives", [])

    return [
        StoryNode(direction=alt["direction"], reasoning=alt["reasoning"])
        for alt in alternatives_data[:3]
    ]


# ═══════════════════════════════════════════════════════════════════════════
# 层6: 路由处理器 (Route Handlers)
# ═══════════════════════════════════════════════════════════════════════════

app = FastAPI(title="DreamWeaver", version="3.0.0")


@app.post("/generate_node", response_model=YellowResponse)
async def generate_node(
    state: Annotated[StoryState, Body()],
    intent_chain: Annotated[RunnableSerializable, Depends(get_intent_chain)],
    alternative_chain: Annotated[RunnableSerializable, Depends(get_alternative_chain)],
):
    """
    节点生成路由 —— 仅执行意图预测与道具校验，不做小说生成。

    用途：前端在正式生成小说前，可以先调用此路由检查道具是否齐全。
         这样可以提前拦截不合规的请求，节省 LLM 调用成本。

    依赖注入解析过程（以本路由为例）：
        当请求到达时，FastAPI 发现函数签名中有：
            intent_chain: Depends(get_intent_chain)
            alternative_chain: Depends(get_alternative_chain)

        FastAPI 会：
        1. 调用 get_settings() → 得到 Settings 实例
        2. 调用 api_key_header_scheme(request) → 得到 header 中的 Key
        3. 调用 get_api_key(header_key, settings) → 得到最终 Key
        4. 调用 get_intent_chain(api_key, settings) → 得到意图链
        5. 调用 get_alternative_chain(api_key, settings) → 得到备选链

        步骤 1-3 只会执行一次（因为 lru_cache），
        步骤 4 和 5 共享同一个 api_key 和 settings 的缓存结果。
    """
    verification = await verify_state_via_llm(state, intent_chain)

    if verification["status"] == "green":
        return YellowResponse(
            status="green",
            message=verification["message"],
            predicted_action=verification["predicted_action"],
            alternatives=[],
        )

    alternatives = await generate_alternatives(state, verification, alternative_chain)

    return YellowResponse(
        status="yellow",
        message=verification["message"],
        predicted_action=verification["predicted_action"],
        alternatives=alternatives,
    )


@app.post("/generate_novel")
async def generate_novel(
    state: Annotated[StoryState, Body()],
    intent_chain: Annotated[RunnableSerializable, Depends(get_intent_chain)],
    novel_chain: Annotated[RunnableSerializable, Depends(get_novel_chain)],
    alternative_chain: Annotated[RunnableSerializable, Depends(get_alternative_chain)],
):
    """
    小说生成路由 —— 意图预测 + 流式小说输出。

    执行流程：
        1. 调用意图预测链，校验道具
        2. 如果黄灯 → 返回 JSONResponse（含备选方案）
        3. 如果绿灯 → 返回 StreamingResponse（SSE 流式输出）

    ====================================================================
    StreamingResponse 底层执行逻辑详解
    ====================================================================

    [为什么用 StreamingResponse 而不是普通 JSON 返回？]
        普通做法：chain.invoke() 等待 20-60 秒，把完整小说文本攒在内存里，
                 然后一次性 return {"content": full_text}。
                 前端在这段时间内只能显示 loading 动画，用户体验极差。

        流式做法：chain.astream() 每生成一个小段文本就立刻通过 HTTP 连接
                 发送给前端，实现 "打字机" 效果。前端可以逐字/逐句渲染。

    [async def + async for 的技术含义]
        async def：
            路由函数是一个协程。当它执行到 await 或 async for 时，
            Python 的 event loop 会让出控制权，去处理其他请求。
            这是 FastAPI 能够同时处理数千并发请求的关键。

        async for chunk in novel_chain.astream(input):
            astream() 返回一个 AsyncIterator（异步迭代器）。
            每次迭代：
                1. event loop 将控制权交给 LLM 的异步回调
                2. LLM 生成一个 token，通过回调唤醒 event loop
                3. 我们的代码 yield 这个 token 的 SSE 格式字符串
                4. ASGI 服务器立即 flush 到 TCP socket
                5. event loop 继续下一次迭代

    [SSE 事件格式说明]
        本接口使用两种 SSE 事件类型：

        事件1: meta — 包含校验通过信息和预测的行动方向
            event: meta
            data: {"status":"green","message":"...","predicted_action":"..."}

        事件2: token — 包含一段生成的小说文本
            event: token
            data: {"token":"他推开..."}

        事件3: done — 标记生成完毕
            event: done
            data: "[DONE]"

        前端 EventSource 可按 event 类型分别处理（例如 meta 用于更新 UI 状态，
        token 用于追加文本，done 用于结束动画）。

    [连接生命周期]
        HTTP 请求 → FastAPI 接收 → 校验道具 →
        → 返回 StreamingResponse(media_type="text/event-stream")
        → ASGI 服务器持续发送 SSE chunk →
        → 小说生成完毕 → 发送 [DONE] → TCP 连接关闭
    """
    # ── 阶段一：意图预测与道具校验 ──
    verification = await verify_state_via_llm(state, intent_chain)

    if verification["status"] == "yellow":
        # 黄灯：道具冲突，不走流式，直接返回标准 JSON
        alternatives = await generate_alternatives(
            state, verification, alternative_chain
        )
        return JSONResponse(
            status_code=200,
            content={
                "status": "yellow",
                "message": verification["message"],
                "predicted_action": verification["predicted_action"],
                "alternatives": [alt.model_dump() for alt in alternatives],
            },
        )

    # ── 阶段二：绿灯 → 构造 SSE 异步生成器 → 流式返回 ──
    chain_input = _build_chain_input(state)
    chain_input["predicted_action"] = verification["predicted_action"]

    async def sse_event_generator() -> AsyncGenerator[str, None]:
        """
        SSE 事件流异步生成器。

        yield 的本质：
            yield 不是 return。它暂停函数执行并返回一个值给调用方，
            然后调用方（ASGI 服务器）消费这个值后，函数从 yield 之后继续执行。
            这就是 "生成器" (generator) 的核心语义。

        异步生成器 (async generator)：
            在 async def 中使用 yield 的函数称为异步生成器。
            它可以用 async for 来消费，每次 yield 之间 event loop 可以
            处理其他协程。这保证了在 LLM 生成 token 的间隙，
            服务器不会阻塞。
        """
        # 第 1 条事件: meta — 告知前端校验通过
        meta = GreenMeta(
            status="green",
            message=verification["message"],
            predicted_action=verification["predicted_action"],
        )
        yield f"event: meta\ndata: {meta.model_dump_json()}\n\n"

        # 第 2-N 条事件: token — 逐段发送小说文本
        async for chunk in novel_chain.astream(chain_input):
            # chunk 是一个 str（StrOutputParser 的输出）
            # 为了健壮性，将其包装为 JSON 对象再放入 SSE
            payload = json.dumps({"token": chunk}, ensure_ascii=False)
            yield f"event: token\ndata: {payload}\n\n"

        # 最后一条事件: done — 告知前端生成完毕
        yield "event: done\ndata: [DONE]\n\n"

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲（生产环境常用）
        },
    )
