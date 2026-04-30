"""
============================================================================
DreamWeaver 配置管理模块 (Configuration Management)
============================================================================

【设计理念】
    工业级后端不会把 os.getenv() 散落在各个文件中。本模块使用
    pydantic-settings 的 BaseSettings 实现集中式配置管理，具备以下优势：

    1. 类型安全：所有配置项都有明确的类型注解，IDE 可自动补全
    2. 自动校验：启动时即校验所有必需配置是否存在，避免运行时才报错
    3. 环境变量映射：自动从 .env 文件 / 系统环境变量中读取，支持前缀过滤
    4. 单一数据源 (Single Source of Truth)：全局只有一个 Settings 实例

【BaseSettings 工作原理】
    pydantic-settings 的 BaseSettings 继承自 pydantic 的 BaseModel，
    它在初始化时会按以下优先级读取配置值（从高到低）：
        1. 构造函数传入的参数（如 Settings(deepseek_api_key="sk-xxx")）
        2. 系统环境变量（如 export DEEPSEEK_API_KEY=sk-xxx）
        3. .env 文件（项目根目录下的 .env 文件）
        4. 字段默认值（Field(default=...)）
    
    因此，开发者只需在 .env 文件中填写密钥，部署时改用环境变量即可，
    代码无需任何改动。这就是 "12-Factor App" 配置原则的实践。

【使用方式】
    from config import settings
    api_key = settings.deepseek_api_key  # 自动从环境变量/.env读取
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """
    DreamWeaver 全局配置类

    所有环境变量均使用 DEEPSEEK_ 前缀，
    对应 .env 文件中的 DEEPSEEK_API_KEY=xxx 等写法。
    """

    # ────────────────── DeepSeek API 连接配置 ──────────────────

    deepseek_api_key: str = Field(
        default="",
        description="DeepSeek API 密钥。可在 .env 中设置 DEEPSEEK_API_KEY，"
                    "或通过 X-API-Key 请求头传入（请求头优先级更高）",
    )

    deepseek_base_url: str = Field(
        default="https://api.deepseek.com",
        description="DeepSeek API 基础地址。兼容 OpenAI SDK 格式，"
                    "因此可直接使用 langchain-openai 的 ChatOpenAI 调用",
    )

    # ────────────────── LLM 模型与参数配置 ──────────────────

    novel_model: str = Field(
        default="deepseek-v4-flash",
        description="小说生成主模型。用于实际的故事续写任务",
    )

    intent_model: str = Field(
        default="deepseek-v4-flash",
        description="意图预测模型。用于动态分析角色下一步需要的道具。"
                    "生产环境中可换成更便宜的模型以降低成本",
    )

    novel_temperature: float = Field(
        default=0.8,
        ge=0.0,
        le=2.0,
        description="小说生成的温度参数。0.8 在创意性和可控性之间取得平衡",
    )

    intent_temperature: float = Field(
        default=0.3,
        ge=0.0,
        le=2.0,
        description="意图预测的温度参数。0.3 较低，确保 JSON 输出稳定可解析",
    )

    novel_max_tokens: int = Field(
        default=2048,
        ge=100,
        le=8192,
        description="小说生成的最大 token 数",
    )

    intent_max_tokens: int = Field(
        default=512,
        ge=100,
        le=2048,
        description="意图预测的最大 token 数。意图预测只需简短 JSON，512 足够",
    )

    # ────────────────── pydantic-settings 元配置 ──────────────────

    model_config = SettingsConfigDict(
        # env_file: 指定从哪个文件加载环境变量（开发环境使用）
        env_file=".env",
        # env_file_encoding: .env 文件的字符编码
        env_file_encoding="utf-8",
        # case_sensitive: 环境变量名是否区分大小写（默认 False，推荐保持）
        case_sensitive=False,
        # extra="ignore": 忽略 .env 中未定义的额外字段，不报错
        extra="ignore",
    )


# ═══════════════════════════════════════════════════════════════════════════
# 全局单例：整个应用共享同一个 Settings 实例
# 这样做的好处：
#   1. 配置只在启动时加载一次，后续都是内存读取（高效）
#   2. 所有模块 import 同一个实例，保证配置一致性
#   3. 配合 FastAPI 的依赖注入，可在测试时替换为 mock 配置
# ═══════════════════════════════════════════════════════════════════════════
settings = Settings()
