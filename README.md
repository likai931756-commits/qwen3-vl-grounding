# Qwen3-VL Single-Image Grounding

使用本地 Qwen3-VL-4B-Instruct 在一张图片中定位指定类别，输出 0～1000 归一化框、原图像素框以及画框结果图。

## 环境

需要可用的 NVIDIA CUDA 环境。模型默认从以下本地目录加载，不会联网下载权重：

```text
/data/datasets/hjc_data/weight/Qwen3-VL-4B-Instruct
```

安装依赖：

```bash
python -m pip install -r requirements.txt
```

## 运行

当前服务器推荐直接复用 `gk-train` 容器中的 `hjc` 环境：

```bash
docker exec -w /home/gk/code/qwen3_vl_grounding gk-train \
  /data/miniconda3/envs/hjc/bin/python test_grounding.py \
    --image '/data/datasets/gk_data/0_回流数据/4_ut197数据/ut197/20260824143654_IR.jpg' \
    --target 'digital multimeter' \
    --output-dir outputs
```

若在其他已安装依赖且 CUDA 可用的环境中，也可以直接执行 `python test_grounding.py ...`。

首版建议 `--target` 使用英文标签。Prompt 与 JSON 支持 Unicode，但 OpenCV 的默认 Hershey 字体不能正确绘制中文标签。

默认生成：

```text
outputs/20260824143654_IR_result.json
outputs/20260824143654_IR_result.jpg
```

自定义参数可查看：

```bash
python test_grounding.py --help
```

## 测试

纯逻辑测试不需要加载模型：

```bash
python -m unittest -v tests.test_grounding
```
