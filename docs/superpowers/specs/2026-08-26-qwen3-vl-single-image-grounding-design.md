# Qwen3-VL 单图 Grounding 设计

使用本地 `/data/datasets/hjc_data/weight/Qwen3-VL-4B-Instruct/` 模型，对单张图片中用户指定的目标做水平框定位，输出结构化 JSON 与画框后的 JPEG。

第一版仅包含单图、单目标文本、0～1000 归一化水平框、JSON 容错与 OpenCV 可视化；不包含 SAM3、OBB、YOLO、批处理、训练或 Web 服务。命令行接受 `--image`、`--target`、`--model-path`、`--output-dir` 和 `--max-new-tokens`。

模型使用 `Qwen3VLForConditionalGeneration` 与 `AutoProcessor` 从本地路径加载。输出 JSON 同时记录归一化框、像素框、图片尺寸、目标词和原始模型回答。解析失败或字段非法时明确报错。

验证图为 `/data/datasets/gk_data/0_回流数据/4_ut197数据/ut197/20260824143654_IR.jpg`（4160×3120）。先以单元测试覆盖 JSON 提取、框校验和坐标转换，再运行真实 GPU 推理。
