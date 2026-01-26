import logging
from typing import List, Optional
from pathlib import Path
import os

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ConfigDict

# 假设你的项目结构中这些模块存在
from runner.aglinment import address_alignment
from configuration.config import (
    MODEL_DIR,
    BEST_MODEL_NAME,
    LABELS,
    MYSQL_CONFIG,
)

from transformers import AutoModelForTokenClassification, AutoTokenizer

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="中文地址标准化解析服务",
    description="支持单条/批量地址解析，返回结构化省市区镇+姓名+电话等字段",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 创建templates目录如果不存在
templates_dir = Path("templates")
templates_dir.mkdir(exist_ok=True)

# 全局模型和 tokenizer（启动时加载一次）
MODEL_PATH = MODEL_DIR / BEST_MODEL_NAME

model = None
tokenizer = None
device = None

try:
    logger.info(f"正在加载模型：{MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH)
    device = next(model.parameters()).device
    model.to(device)
    model.eval()
    logger.info(f"模型加载成功，运行在 {device}")
except Exception as e:
    logger.critical(f"模型加载失败，无法启动服务: {e}", exc_info=True)
    raise RuntimeError("模型加载失败")


# 请求体模型 - 支持批量
class AddressAlignmentRequest(BaseModel):
    messages: List[str] = Field(
        ...,
        description="地址文本列表，支持单条或批量传入",
        min_length=1,
        examples=[
            ["中国浙江省杭州市余杭区葛墩路27号楼傅婷15830444519"],
            [
                "中国浙江省杭州市余杭区葛墩路27号楼傅婷15830444519",
                "高霞 13139243427北京市市辖区东风街道27号楼"
            ]
        ]
    )


# 单条地址结果模型
class AddressResult(BaseModel):
    prov: Optional[str] = Field(None, description="省份")
    city: Optional[str] = Field(None, description="城市")
    district: Optional[str] = Field(None, description="区/县")
    town: Optional[str] = Field(None, description="街道/镇/乡")
    detail: Optional[str] = Field(None, description="详细地址")
    name: Optional[str] = Field(None, description="姓名")
    phone: Optional[str] = Field(None, description="电话号码")

    # Pydantic v2的正确配置方式
    model_config = ConfigDict(extra="allow")


# 响应模型
class AddressAlignmentResponse(BaseModel):
    results: List[AddressResult]
    count: int = Field(..., description="返回的结果数量")
    success: bool = Field(True, description="是否全部处理成功")


@app.get("/")
async def homepage():
    """首页，返回前端页面"""
    return FileResponse("templates/index.html")


@app.post("/address_alignment", response_model=AddressAlignmentResponse)
async def address_alignment_endpoint(request: AddressAlignmentRequest):
    """
    地址解析接口
    - 支持单条或批量地址输入
    - 返回标准化后的结构化地址
    """
    texts = [t.strip() for t in request.messages if t.strip()]  # 去除空字符串

    if not texts:
        raise HTTPException(status_code=400, detail="messages 中没有有效的地址文本")

    try:
        # 调用核心解析函数（支持 list[str]）
        aligned_results, _ = address_alignment(
            texts=texts,
            model=model,
            tokenizer=tokenizer,
            label_names=LABELS,
            mysql_config=MYSQL_CONFIG
        )

        # 处理结果，过滤无效 key（如空字符串 key）
        cleaned_results = []
        for addr_dict in aligned_results:
            # 只保留我们关心的字段，忽略 '' 等垃圾 key
            cleaned = {}
            for k, v in addr_dict.items():
                if k in AddressResult.model_fields and v is not None and v.strip():
                    cleaned[k] = v.strip()

            # 如果某些关键字段缺失，可以在这里补充默认值或日志
            cleaned_results.append(AddressResult(**cleaned))

        return AddressAlignmentResponse(
            results=cleaned_results,
            count=len(cleaned_results),
            success=True
        )

    except Exception as e:
        logger.error(f"地址解析异常: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"服务器内部错误，请稍后重试。错误信息：{str(e)}"
        )


if __name__ == "__main__":
    print("=" * 50)
    print("启动地址解析服务...")
    print(f"服务地址: http://localhost:8089")
    print(f"API文档: http://localhost:8089/docs")
    print("=" * 50)

    # 修复：直接传app对象，而不是字符串
    uvicorn.run(
        app,  # ← 这里直接传app对象
        host="0.0.0.0",
        port=8089,
        reload=False,  # 开发时可以改为True，但需要处理import问题
        log_level="info"
    )