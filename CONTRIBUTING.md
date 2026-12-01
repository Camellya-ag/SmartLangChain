# 参与贡献

smartLangChain 是用于学习 LLM 应用组件与组合思想的轻量项目。欢迎报告问题、改进文档、添加示例或提交代码；较大的功能建议先在 Issue 中说明使用场景和设计。

## 本地开发

需要 Python 3.10 或更高版本。在仓库根目录创建虚拟环境并安装：

```bash
python -m venv .venv
```

Linux/macOS 使用 `source .venv/bin/activate`，Windows PowerShell 使用 `.venv\Scripts\Activate.ps1`，然后运行：

```bash
python -m pip install -e .
python examples/basic_rag.py
python -m unittest discover -s tests -v
```

运行 `python scripts/run_examples.py` 可检查所有示例的离线模式。验证安装包可运行 `python scripts/verify_wheel.py`：该脚本在临时目录构建并安装 wheel，再运行测试；构建依赖可能需要网络。

## 提交变更

- 保持改动聚焦，并为新的公开行为补充必要的测试和文档或示例。
- 保留项目的教学定位和标准库运行时依赖；如需引入依赖，先说明原因。
- 提交说明请描述问题、改动和验证方式。请勿提交密钥、真实对话数据或本地数据库。
- 涉及模型服务时，可用离线假模型或模拟响应验证；实际服务兼容性请说明验证范围。

参与贡献即表示你同意按项目的 [MIT 许可证](LICENSE) 提供你的贡献。
