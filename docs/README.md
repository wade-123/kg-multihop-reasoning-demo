# 论文与演示视频下载说明

文件本身是正常的二进制文件。GitHub 网页预览页上的“网页另存为”保存的是 HTML，不是真正的 Word/视频文件，可能出现“文件损坏”或无法播放。

## 推荐下载

请使用英文文件名副本，点击后在 GitHub 文件页右上角点击 **Download raw file**：

| 内容 | 推荐文件 | 原始文件名 |
|---|---|---|
| 课程论文 Word 版 | [paper.docx](./paper.docx) | [202325220807_李维伦_知识图谱多跳推理技术综述与混合原型系统实现.docx](./202325220807_李维伦_知识图谱多跳推理技术综述与混合原型系统实现.docx) |
| 项目运行视频（47.73 秒） | [demo.mp4](./demo.mp4) | [项目运行视频.mp4](./项目运行视频.mp4) |

也可以直接克隆整个仓库：

```bash
git clone https://github.com/wade-123/kg-multihop-reasoning-demo.git
```

## 校验文件是否完整

文件校验值见 [SHA256SUMS.txt](./SHA256SUMS.txt)。下载后在 PowerShell 中执行：

```powershell
Get-FileHash .\paper.docx -Algorithm SHA256
Get-FileHash .\demo.mp4 -Algorithm SHA256
```

结果应与 `SHA256SUMS.txt` 中对应行一致。正确文件特征：`paper.docx` 是 ZIP 格式（开头为 `PK`），`demo.mp4` 开头为 `ftyp`。
