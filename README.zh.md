<p align="right"><a href="README.md">English</a> · <b>简体中文</b></p>

# 欢迎来到 fastai

fastai 通过现代最佳实践简化了快速、精准神经网络的训练

[![CI](https://github.com/fastai/fastai/actions/workflows/main.yml/badge.svg)](https://github.com/fastai/fastai/actions/workflows/main.yml) [![PyPI](https://img.shields.io/pypi/v/fastai?color=blue&label=pypi%20version)](https://pypi.org/project/fastai/#description) [![Conda (channel only)](https://img.shields.io/conda/vn/fastai/fastai?color=seagreen&label=conda%20version)](https://anaconda.org/fastai/fastai)

## 安装

借助 [Google Colab](https://colab.research.google.com/)，您无需任何本地安装即可使用 fastai。事实上，本文档的每一页也都提供了交互式 Notebook 版本——点击任意页面顶部的 "Open in colab" 即可打开（请务必将 Colab 运行时类型更改为 "GPU" 以获得更快的运行速度！）。更多信息请参阅 fast.ai 文档中的[使用 Colab](https://course19.fast.ai/start_colab.html) 说明。

您也可以通过以下命令在本地机器上安装 fastai：`pip install fastai`。

为确保您的机器上安装了最适配的 PyTorch 版本，建议先参照官方指引[安装 PyTorch](https://pytorch.org/get-started/locally/)。

如果您计划亲自参与 fastai 开发，或希望体验前沿最新特性，可以使用可编辑安装（editable install；若采用此方式，建议同时以可编辑方式安装 [fastcore](https://github.com/fastai/fastcore) 以保持同步）。请先安装 PyTorch，随后执行：

```
git clone https://github.com/fastai/fastai
pip install -e "fastai[dev]"
```

## 学习 fastai

开始学习 fastai（以及深度学习）的最佳方式是阅读[同名书籍](https://www.amazon.com/Deep-Learning-Coders-fastai-PyTorch/dp/1492045527)，并完成[免费在线课程](https://course.fast.ai)。

想要了解 fastai 的强大能力，请查看[快速入门](https://docs.fast.ai/quick_start.html)，它展示了如何用大约 5 行代码构建图像分类器、图像分割模型、文本情感分析模型、推荐系统以及表格数据模型。对于各类应用场景，代码风格都高度一致。

阅读[教程](https://docs.fast.ai/tutorial.html)，学习如何在您自己的数据集上训练模型。使用左侧导航栏即可浏览 fastai 完整文档——其中的每一个类、函数和方法均有详细文档说明。

如需深入了解本库的设计理念与研发动机，请阅读[同行评审论文](https://www.mdpi.com/2078-2489/11/2/108/htm)。

## 关于 fastai

fastai 是一个深度学习库，既为工程实践者提供能够快速、轻松在标准深度学习领域取得顶尖（state-of-the-art）成果的高层组件，也为研究人员提供可自由组合搭配以构建新方法的底层组件。它致力于在不显著牺牲易用性、灵活性或性能的前提下兼顾上述两个目标。这得益于其精心设计的分层架构——通过解耦的抽象表达，提炼出许多深度学习与数据处理技术背后的共通模式。借助底层 Python 语言的动态特性和 PyTorch 库的灵活性，这些抽象得以简洁而清晰地实现。fastai 包含以下核心特性：

- 面向 Python 的全新类型分派（type dispatch）系统，以及用于张量的语义类型层次结构
- 经过 GPU 优化、且可通过纯 Python 扩展的计算机视觉库
- 将现代优化器的通用功能重构为两个基础组件的优化器设计，使得仅需 4–5 行代码即可实现新的优化算法
- 新颖的双向回调（2-way callback）系统，可在训练过程中的任意时刻访问并修改数据、模型或优化器的任何部分
- 全新的数据块（data block）API
- 以及更多特性……

fastai 围绕两大主要设计目标构建：既要平易近人、能够快速产出成果，又要具备极高的可定制性与可扩展性。它建立在一系列分层底层 API 之上，提供可组合的构建模块。通过这种方式，希望重写部分高层 API 或定制特定行为以满足自身需求的用户，无需深入学习最底层的实现细节。

<img src="images/layered.png" alt="Layered API" width="345" />

## 从其他框架迁移

您可以非常轻松地从原生 PyTorch 或任何基于 PyTorch 的其他库迁移至 fastai，甚至可以与其他库协同使用。通常情况下，您可以保留现有的全部数据处理代码，同时大幅减少训练阶段所需的编码量，并更便捷地应用现代最佳实践。以下主流框架的迁移指南可帮助您快速上手：

- [原生 PyTorch](https://docs.fast.ai/tutorials/migrating/migrating_pytorch.html)
- [Lightning](https://docs.fast.ai/tutorials/migrating/migrating_lightning.html)

## Windows 支持

由于 Python 多进程在 Jupyter 与 Windows 环境下存在兼容性问题，`Dataloader` 的 `num_workers` 会自动重置为 0，以避免 Jupyter 挂起卡死。这使得在 Windows 上的 Jupyter 中运行计算机视觉等任务比在 Linux 上慢数倍。如果您在脚本中直接运行 fastai，则不受此限制。

请参阅[此示例](https://github.com/fastai/fastai/blob/main/ship/examples/dataloader_spawn.py)，了解如何在 Windows 上充分发挥 fastai API 的性能。

我们更建议改用适用于 Linux 的 Windows 子系统（WSL）——采用该方案后，您可以直接按常规 Linux 方式安装，且不会遇到任何 `num_workers` 相关问题。

## 测试

要并行运行测试，请执行：

`ship-test`

为确保所有测试顺利通过，您需要先安装 `pyproject.toml` 中的 `dev` 依赖项：

`pip install -e '.[dev]'`

测试基于 `fastship` 编写，具体用法可参考 `test_eq` 的相关文档。

## 参与贡献

在提交 Notebook 修改之前，请先运行 `ship-clean`（或配置 [fastship git 差异对比与合并驱动](https://ship.fast.ai/tutorials/git_friendly_jupyter.html)），以剥离冗余的 Notebook 元数据并避免合并冲突。

在仓库中完成修改后，您应当运行 `ship-prepare` 并根据需要进行相应调整，以确保所有测试通过。

## Docker 容器

如果您对本项目的官方 Docker 容器镜像感兴趣，可在[此处](https://github.com/fastai/docker-containers#fastai)查看并获取。

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月22日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
